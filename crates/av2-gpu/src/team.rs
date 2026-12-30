//! Threads that borrow data like those of [`std::thread::scope`], but stay alive between
//! uses, because starting a thread takes long on some systems.
use crate::{Error, Result};
use std::{
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Mutex,
        mpsc::{Receiver, Sender, channel},
    },
    thread::JoinHandle,
};

type Job<'a> = Box<dyn FnOnce() + Send + 'a>;

struct Member {
    /// `None` when dropped
    jobs: Option<Sender<Job<'static>>>,
    /// Receives something after each job.
    done: Receiver<()>,
    thread: Option<JoinHandle<()>>,
}

impl Member {
    fn new() -> std::io::Result<Self> {
        let (jobs, own_jobs) = channel::<Job<'static>>();
        let (own_done, done) = channel();
        let run = move || {
            for job in own_jobs {
                // The job reports its panic itself, by not returning anything.
                let _ = catch_unwind(AssertUnwindSafe(job));
                if own_done.send(()).is_err() {
                    break;
                }
            }
        };
        let thread = std::thread::Builder::new().name("av2 team".into()).spawn(run)?;
        Ok(Self { jobs: Some(jobs), done, thread: Some(thread) })
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// As many threads as were ever necessary at the same time.
#[derive(Default)]
pub(crate) struct Team(Vec<Member>);

/// Where jobs can start that may borrow everything that lives for `'env`.
pub(crate) struct Scope<'scope, 'env: 'scope> {
    /// Idle threads and threads that currently have a job.
    members: Mutex<(Vec<Member>, Vec<Member>)>,
    /// Makes both lifetimes invariant, as in the standard library.
    scope: PhantomData<&'scope mut &'scope ()>,
    env: PhantomData<&'env mut &'env ()>,
}

/// The result of a job.
pub(crate) struct Handle<T>(Receiver<T>);

impl<T> Handle<T> {
    /// Waits for the end of the job. Fails if it panicked.
    pub fn join(self) -> Result<T> {
        self.0.recv().map_err(|_| Error::Stopped)
    }
}

impl<'scope> Scope<'scope, '_> {
    /// Runs a job on a thread that has nothing else to do.
    pub fn spawn<T: Send + 'scope>(
        &'scope self,
        job: impl FnOnce() -> T + Send + 'scope,
    ) -> Result<Handle<T>> {
        let (sender, result) = channel();
        let job: Job<'scope> = Box::new(move || {
            let _ = sender.send(job());
        });
        // SAFETY: the types differ only in the lifetime. `Team::scope` returns, even after a
        // panic, only when all jobs have ended and were dropped, so that nothing that they
        // borrow for 'scope is gone before.
        let job = unsafe { std::mem::transmute::<Job<'scope>, Job<'static>>(job) };
        let mut members = self.members.lock().unwrap_or_else(|e| e.into_inner());
        let (idle, busy) = &mut *members;
        let member = match idle.pop() {
            Some(member) => member,
            None => Member::new().map_err(Error::Thread)?,
        };
        let Some(jobs) = member.jobs.as_ref() else {
            return Err(Error::Stopped);
        };
        if jobs.send(job).is_err() {
            return Err(Error::Stopped);
        }
        busy.push(member);
        Ok(Handle(result))
    }
}

impl Team {
    /// Runs `run`, and waits for all jobs that it starts.
    pub fn scope<'env, T>(
        &mut self,
        run: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
    ) -> T {
        let scope = Scope {
            members: Mutex::new((std::mem::take(&mut self.0), Vec::new())),
            scope: PhantomData,
            env: PhantomData,
        };
        let result = catch_unwind(AssertUnwindSafe(|| run(&scope)));
        let mut healthy = Vec::new();
        loop {
            let busy = {
                let mut members = scope.members.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut members.1)
            };
            if busy.is_empty() {
                break;
            }
            for member in busy {
                // An error means that the thread died; discard it so it is not reused.
                if member.done.recv().is_ok() {
                    healthy.push(member);
                }
            }
        }
        let mut idle =
            std::mem::take(&mut scope.members.lock().unwrap_or_else(|e| e.into_inner()).0);
        idle.extend(healthy);
        self.0 = idle;
        result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_borrow_and_threads_stay() {
        let mut team = Team::default();
        for round in 0..3 {
            let mut values = vec![round; 3];
            let sum: i32 = team.scope(|scope| {
                let jobs = values.iter_mut().map(|value| {
                    scope.spawn(move || {
                        *value += 1;
                        *value
                    })
                });
                let jobs: Vec<_> = jobs.collect::<Result<_>>().unwrap();
                jobs.into_iter().map(|job| job.join().unwrap()).sum()
            });
            assert_eq!((sum, values), (3 * (round + 1), vec![round + 1; 3]));
            assert_eq!(team.0.len(), 3);
        }
    }

    #[test]
    fn jobs_end_before_a_panic_continues() {
        let mut team = Team::default();
        let mut value = 0;
        let result = catch_unwind(AssertUnwindSafe(|| {
            team.scope(|scope| {
                let job = || {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    value = 1;
                };
                scope.spawn(job).unwrap();
                panic!("expected");
            })
        }));
        assert!(result.is_err());
        assert_eq!(value, 1);
        let failed = team.scope(|scope| scope.spawn(|| panic!("expected")).unwrap().join());
        assert!(failed.is_err());
        assert!(team.scope(|scope| scope.spawn(|| 7).unwrap().join()).is_ok_and(|v| v == 7));
    }

    #[test]
    fn nested_spawn_does_not_deadlock() {
        let mut team = Team::default();
        let value = team.scope(|scope| {
            let outer = scope
                .spawn(|| {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    scope.spawn(|| 42).unwrap().join().unwrap()
                })
                .unwrap();
            // Return without joining `outer` so Team::scope waits while `outer` spawns.
            let _ = outer;
            7
        });
        assert_eq!(value, 7);
    }
}
