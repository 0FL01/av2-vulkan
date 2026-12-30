//! av2play: plays a length-delimited AV2 stream in a window.
//!
//!     av2play <input.obu> [--fps N] [--cpu]
//!
//! Decodes on the GPU (Vulkan compute) when a device is available, sharing the
//! device with the presenter for zero-copy display, else falls back to the CPU.
//! `--fps` sets the frame rate, since raw OBU streams carry no timing (default 25).

mod present;

use av2_bitstream::{Obu, leb128};
use av2_decoder::{Decoder as CpuDecoder, Frame};
use present::Presenter;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

#[cfg(feature = "gpu")]
use av2_gpu::{Context, Decoder as GpuDecoder};

enum ShownFrame {
    Cpu(Arc<Frame>),
    #[cfg(feature = "gpu")]
    Gpu(Arc<av2_gpu::Picture>),
}

impl ShownFrame {
    fn width(&self) -> u32 {
        match self {
            Self::Cpu(frame) => frame.width,
            #[cfg(feature = "gpu")]
            Self::Gpu(picture) => picture.width,
        }
    }

    fn height(&self) -> u32 {
        match self {
            Self::Cpu(frame) => frame.height,
            #[cfg(feature = "gpu")]
            Self::Gpu(picture) => picture.height,
        }
    }
}

enum Dec {
    Cpu(Box<CpuDecoder>),
    #[cfg(feature = "gpu")]
    Gpu(Option<Box<GpuDecoder>>),
}

impl Dec {
    #[cfg(feature = "gpu")]
    fn open(use_gpu: bool) -> Result<(Self, Option<Arc<Context>>, &'static str), String> {
        if use_gpu {
            let instance_exts = Presenter::instance_extensions();
            let device_exts = Presenter::device_extensions();
            if let Ok(context) = Context::with_present(None, &instance_exts, device_exts)
                && let Ok(decoder) = GpuDecoder::new(&context)
            {
                return Ok((Self::Gpu(Some(Box::new(decoder))), Some(context), "GPU"));
            }
        }
        Ok((Self::Cpu(Box::default()), None, "CPU"))
    }

    #[cfg(not(feature = "gpu"))]
    fn open(_use_gpu: bool) -> Result<(Self, &'static str), String> {
        Ok((Self::Cpu(Box::default()), "CPU"))
    }

    fn feed(&mut self, obu: &Obu, shown: &mut VecDeque<ShownFrame>) -> Result<(), String> {
        match self {
            Self::Cpu(decoder) => {
                shown.extend(
                    decoder
                        .decode(obu)
                        .map_err(|e| e.to_string())?
                        .into_iter()
                        .map(ShownFrame::Cpu),
                );
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(slot) => {
                let decoder = slot.as_mut().ok_or("decoder was flushed")?;
                shown.extend(
                    decoder
                        .decode(obu)
                        .map_err(|e| e.to_string())?
                        .into_iter()
                        .map(ShownFrame::Gpu),
                );
            }
        }
        Ok(())
    }

    fn finish(&mut self, shown: &mut VecDeque<ShownFrame>) -> Result<(), String> {
        match self {
            Self::Cpu(decoder) => {
                shown.extend(
                    decoder.finish().map_err(|e| e.to_string())?.into_iter().map(ShownFrame::Cpu),
                );
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(slot) => {
                if let Some(decoder) = slot.take() {
                    shown.extend(
                        decoder
                            .finish()
                            .map_err(|e| e.to_string())?
                            .into_iter()
                            .map(ShownFrame::Gpu),
                    );
                }
            }
        }
        Ok(())
    }
}

struct App {
    data: Vec<u8>,
    /// Byte ranges of the length-delimited OBUs: (after the size, end).
    obus: Vec<(usize, usize)>,
    index: usize,
    decoder: Dec,
    #[cfg(feature = "gpu")]
    gpu_context: Option<Arc<Context>>,
    shown: VecDeque<ShownFrame>,
    eos: bool,
    // Drop presenter (and its VkSurfaceKHR) before the window.
    presenter: Option<Presenter>,
    window: Option<Arc<Window>>,
    next_frame: Instant,
    frame_duration: Duration,
    sized: bool,
}

impl App {
    /// Decodes until a picture is ready to show or the stream ends.
    fn pump(&mut self) -> Result<(), String> {
        while self.shown.is_empty() && !self.eos {
            if self.index >= self.obus.len() {
                self.eos = true;
                self.decoder.finish(&mut self.shown)?;
                break;
            }
            let (start, end) = self.obus[self.index];
            self.index += 1;
            let obu = Obu::parse(&self.data[start..end]).map_err(|e| e.to_string())?;
            self.decoder.feed(&obu, &mut self.shown)?;
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
        let window = event_loop
            .create_window(Window::default_attributes().with_title("av2play"))
            .expect("create window");
        let window = Arc::new(window);
        // A local, so that what it holds is dropped before the window in every edition.
        #[cfg(feature = "gpu")]
        let presenter = if let Some(context) = self.gpu_context.take() {
            match Presenter::with_context(&window, context) {
                Ok(presenter) => Ok(presenter),
                Err(e) => {
                    eprintln!("av2play: shared GPU present unavailable ({e}), falling back to CPU");
                    self.decoder = Dec::Cpu(Box::default());
                    Presenter::new(&window)
                }
            }
        } else {
            Presenter::new(&window)
        };
        #[cfg(not(feature = "gpu"))]
        let presenter = Presenter::new(&window);
        match presenter {
            Ok(presenter) => {
                self.presenter = Some(presenter);
                self.window = Some(window);
            }
            Err(e) => {
                eprintln!("av2play: no presentable Vulkan device: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let WindowEvent::CloseRequested = event {
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        if now < self.next_frame {
            event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
            return;
        }
        if let Err(e) = self.pump() {
            eprintln!("av2play: decode: {e}");
            event_loop.exit();
            return;
        }
        let Some(frame) = self.shown.pop_front() else {
            // The stream is over.
            event_loop.exit();
            return;
        };
        if !self.sized {
            self.sized = true;
            if let Some(window) = &self.window {
                let _ = window.request_inner_size(winit::dpi::PhysicalSize::new(
                    frame.width(),
                    frame.height(),
                ));
            }
        }
        if let (Some(presenter), Some(window)) = (&mut self.presenter, &self.window) {
            let result = match &frame {
                ShownFrame::Cpu(frame) => presenter.show(frame, window),
                #[cfg(feature = "gpu")]
                ShownFrame::Gpu(picture) => presenter.show_gpu(picture, window),
            };
            if let Err(e) = result {
                eprintln!("av2play: present: {e}");
                event_loop.exit();
                return;
            }
        }
        self.next_frame = now + self.frame_duration;
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = None;
    let mut fps = 25.0f64;
    let mut cpu = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--fps" => fps = args.next().ok_or("--fps needs a value")?.parse()?,
            "--cpu" => cpu = true,
            _ if input.is_none() => input = Some(arg),
            _ => return Err(format!("unexpected argument: {arg}").into()),
        }
    }
    if !(fps > 0.0 && fps.is_finite()) {
        return Err(format!("invalid --fps value: {fps}").into());
    }
    let input = input.ok_or(
        "usage: av2play <input.obu> [--fps N] [--cpu]\n\
                             sample clips: clips/tears1080.obu, clips/tears4k.obu",
    )?;
    let data = std::fs::read(&input).map_err(|e| format!("cannot read {input}: {e}"))?;

    // Split the stream into OBU byte ranges.
    let mut obus = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let (len, used) = leb128(&data[pos..])?;
        let Ok(len) = usize::try_from(len) else { break };
        let Some(start) = pos.checked_add(used) else { break };
        let Some(end) = start.checked_add(len) else { break };
        if end > data.len() {
            break;
        }
        obus.push((start, end));
        pos = end;
    }

    #[cfg(feature = "gpu")]
    let (decoder, gpu_context, backend) = Dec::open(!cpu)?;
    #[cfg(not(feature = "gpu"))]
    let (decoder, backend) = Dec::open(!cpu)?;
    eprintln!("av2play: decoding {input} on the {backend} at {fps} fps");
    let mut app = App {
        data,
        obus,
        index: 0,
        decoder,
        #[cfg(feature = "gpu")]
        gpu_context,
        shown: VecDeque::new(),
        eos: false,
        window: None,
        presenter: None,
        next_frame: Instant::now(),
        frame_duration: Duration::from_secs_f64(1.0 / fps),
        sized: false,
    };
    let event_loop = EventLoop::new()?;
    event_loop.run_app(&mut app)?;
    Ok(())
}
