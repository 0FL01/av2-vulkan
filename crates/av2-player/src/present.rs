//! Presents decoded frames in a winit window: a Vulkan swapchain and one
//! graphics pipeline whose fragment shader converts the YUV planes to RGB.
//!
//! When built with the `gpu` feature and given an [`av2_gpu::Context`], decoded
//! GPU buffers are bound directly for zero-copy presentation. Otherwise frames
//! are uploaded through host-visible staging buffers.

use ash::{khr, vk};
use av2_bitstream::ChromaFormat;
use av2_decoder::Frame;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};
use winit::raw_window_handle::{
    HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use winit::window::Window;

#[cfg(windows)]
use ash::khr::win32_surface;
#[cfg(all(unix, not(target_os = "macos")))]
use ash::khr::{wayland_surface, xlib_surface};

const BLIT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/blit.spv"));
const YUV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/yuv.spv"));

/// The push constants of yuv.frag, 64 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    stride: [i32; 4],
    offset: [i32; 4],
    size_fmt: [i32; 4],
    color: [i32; 4],
}

fn fit_viewport(
    extent: vk::Extent2D,
    frame_w: i32,
    frame_h: i32,
    sar: Option<(u32, u32)>,
) -> (vk::Viewport, vk::Rect2D) {
    let (ew, eh) = (extent.width as f64, extent.height as f64);
    let (fw, fh) = (frame_w.max(1) as f64, frame_h.max(1) as f64);
    let dw = match sar {
        Some((num, den)) if num > 0 && den > 0 => fw * (f64::from(num) / f64::from(den)),
        _ => fw,
    };
    let scale = (ew / dw).min(eh / fh);
    let vw = (dw * scale).round().clamp(1.0, ew) as u32;
    let vh = (fh * scale).round().clamp(1.0, eh) as u32;
    let x = extent.width.saturating_sub(vw) / 2;
    let y = extent.height.saturating_sub(vh) / 2;
    let viewport = vk::Viewport::default()
        .x(x as f32)
        .y(y as f32)
        .width(vw as f32)
        .height(vh as f32)
        .max_depth(1.0);
    let scissor = vk::Rect2D::default()
        .offset(vk::Offset2D { x: x as i32, y: y as i32 })
        .extent(vk::Extent2D { width: vw, height: vh });
    (viewport, scissor)
}

fn layout_code(format: ChromaFormat) -> i32 {
    match format {
        ChromaFormat::Monochrome => 1,
        ChromaFormat::Yuv420 => 2,
        ChromaFormat::Yuv422 => 3,
        ChromaFormat::Yuv444 => 4,
    }
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

/// One plane as a persistently mapped host-visible buffer, grown as needed.
struct PlaneBuffer {
    device: ash::Device,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut c_void,
    capacity: vk::DeviceSize,
}

impl PlaneBuffer {
    fn new(device: &ash::Device, memory_properties: vk::PhysicalDeviceMemoryProperties) -> Self {
        Self {
            device: device.clone(),
            memory_properties,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: ptr::null_mut(),
            capacity: 0,
        }
    }

    fn ensure(&mut self, bytes: vk::DeviceSize) -> Result<(), vk::Result> {
        let bytes = bytes.max(4);
        if bytes <= self.capacity {
            return Ok(());
        }
        unsafe {
            let info = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
            let buffer = self.device.create_buffer(&info, None)?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let kind = match self.memory_properties.memory_types
                [..self.memory_properties.memory_type_count as usize]
                .iter()
                .enumerate()
                .find(|(i, t)| {
                    requirements.memory_type_bits & (1u32 << i) != 0
                        && t.property_flags.contains(
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                })
                .map(|(i, _)| i as u32)
            {
                Some(kind) => kind,
                None => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
                }
            };
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(kind);
            let memory = match self.device.allocate_memory(&alloc, None) {
                Ok(memory) => memory,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buffer, memory, 0) {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
                return Err(e);
            }
            let mapped = match self.device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())
            {
                Ok(mapped) => mapped,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    return Err(e);
                }
            };
            if self.buffer != vk::Buffer::null() {
                self.device.unmap_memory(self.memory);
                self.device.destroy_buffer(self.buffer, None);
                self.device.free_memory(self.memory, None);
            }
            self.buffer = buffer;
            self.memory = memory;
            self.mapped = mapped;
            self.capacity = bytes;
        }
        Ok(())
    }

    fn upload(&mut self, samples: &[u16]) -> Result<(), vk::Result> {
        let bytes = samples.len() as vk::DeviceSize * 2;
        self.ensure(bytes)?;
        unsafe {
            ptr::copy_nonoverlapping(
                samples.as_ptr() as *const u8,
                self.mapped as *mut u8,
                bytes as usize,
            );
        }
        Ok(())
    }
}

impl Drop for PlaneBuffer {
    fn drop(&mut self) {
        if self.buffer != vk::Buffer::null() {
            unsafe {
                self.device.unmap_memory(self.memory);
                self.device.destroy_buffer(self.buffer, None);
                self.device.free_memory(self.memory, None);
            }
        }
    }
}

fn create_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    window: &Window,
) -> Result<vk::SurfaceKHR, String> {
    let window_handle = window.window_handle().map_err(|e| e.to_string())?;
    let display_handle = window.display_handle().map_err(|e| e.to_string())?;
    let surface = unsafe {
        match (display_handle.as_raw(), window_handle.as_raw()) {
            #[cfg(windows)]
            (RawDisplayHandle::Windows(_), RawWindowHandle::Win32(handle)) => {
                let loader = win32_surface::Instance::new(entry, instance);
                let info = vk::Win32SurfaceCreateInfoKHR::default()
                    .hwnd(handle.hwnd.get())
                    .hinstance(handle.hinstance.map_or(0, |i| i.get()));
                loader.create_win32_surface(&info, None)
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            (RawDisplayHandle::Xlib(display), RawWindowHandle::Xlib(window)) => {
                let loader = xlib_surface::Instance::new(entry, instance);
                let info = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(display.display.map_or(std::ptr::null_mut(), |p| p.as_ptr()))
                    .window(window.window);
                loader.create_xlib_surface(&info, None)
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            (RawDisplayHandle::Wayland(display), RawWindowHandle::Wayland(window)) => {
                let loader = wayland_surface::Instance::new(entry, instance);
                let info = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(display.display.as_ptr())
                    .surface(window.surface.as_ptr());
                loader.create_wayland_surface(&info, None)
            }
            _ => return Err("unsupported windowing system".into()),
        }
    };
    surface.map_err(|e| format!("{e:?}"))
}

struct OwnedVulkan {
    /// Keeps the Vulkan loader alive for as long as the instance.
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
}

enum VkOwner {
    Owned(Box<OwnedVulkan>),
    #[cfg(feature = "gpu")]
    Shared(Arc<av2_gpu::Context>),
}

impl VkOwner {
    fn instance(&self) -> &ash::Instance {
        match self {
            Self::Owned(owned) => &owned.instance,
            #[cfg(feature = "gpu")]
            Self::Shared(context) => context.instance(),
        }
    }

    fn device(&self) -> &ash::Device {
        match self {
            Self::Owned(owned) => &owned.device,
            #[cfg(feature = "gpu")]
            Self::Shared(context) => context.device(),
        }
    }
}

/// Wraps a winit window in a Vulkan presenter.
pub struct Presenter {
    owner: VkOwner,
    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swapchain_loader: khr::swapchain::Device,
    queue: Arc<Mutex<vk::Queue>>,
    physical: vk::PhysicalDevice,
    swapchain: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    fence: vk::Fence,
    /// One buffer per plane; the chroma buffers exist even for monochrome.
    planes: Vec<PlaneBuffer>,
    /// When true, prefer IMMEDIATE > MAILBOX > FIFO for uncapped playback.
    uncapped: bool,
    /// Keeps the currently presented GPU picture alive until the next fence wait.
    #[cfg(feature = "gpu")]
    in_flight_picture: Option<Arc<av2_gpu::Picture>>,
}

impl Presenter {
    /// Returns the WSI instance extensions needed to create a swapchain surface.
    pub fn instance_extensions() -> Vec<*const c_char> {
        let mut names = vec![khr::surface::NAME.as_ptr()];
        #[cfg(windows)]
        names.push(win32_surface::NAME.as_ptr());
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            names.push(xlib_surface::NAME.as_ptr());
            names.push(wayland_surface::NAME.as_ptr());
        }
        names
    }

    /// Returns the device extensions required for swapchain presentation.
    #[cfg(feature = "gpu")]
    pub fn device_extensions() -> &'static [*const c_char] {
        // SAFETY: static pointer to ash's 'static CStr literal.
        const SWAPCHAIN: [*const c_char; 1] = [khr::swapchain::NAME.as_ptr()];
        &SWAPCHAIN
    }

    pub fn new(window: &Window, uncapped: bool) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| e.to_string())?;
        let mut extension_names = Self::instance_extensions();
        // Enable only the WSI extensions the driver actually supports.
        let supported = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|e| format!("{e:?}"))?;
        extension_names.retain(|&name| {
            let wanted = unsafe { CStr::from_ptr(name) };
            supported.iter().any(|e| e.extension_name_as_c_str().ok() == Some(wanted))
        });
        let app = vk::ApplicationInfo::default()
            .application_name(c"av2play")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&extension_names);
        let instance =
            unsafe { entry.create_instance(&info, None) }.map_err(|e| format!("{e:?}"))?;

        let surface = create_surface(&entry, &instance, window)?;
        let surface_loader = khr::surface::Instance::new(&entry, &instance);

        // Pick a device with a graphics+present queue and swapchain support,
        // preferring discrete GPUs.
        let mut candidates = Vec::new();
        for physical in
            unsafe { instance.enumerate_physical_devices() }.map_err(|e| format!("{e:?}"))?
        {
            let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
                .map_err(|e| format!("{e:?}"))?;
            if !extensions
                .iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(khr::swapchain::NAME))
            {
                continue;
            }
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            for (i, family) in families.iter().enumerate() {
                if !family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    continue;
                }
                let present = unsafe {
                    surface_loader.get_physical_device_surface_support(physical, i as u32, surface)
                }
                .map_err(|e| format!("{e:?}"))?;
                if present {
                    let properties = unsafe { instance.get_physical_device_properties(physical) };
                    let discrete = properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                    candidates.push((discrete, physical, i as u32));
                }
            }
        }
        candidates.sort_by_key(|(discrete, _, _)| !*discrete);
        let Some((_, physical, family)) = candidates.first().copied() else {
            return Err("no Vulkan device with a present queue".into());
        };

        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let extensions = [khr::swapchain::NAME.as_ptr()];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&extensions);
        let device = unsafe { instance.create_device(physical, &device_info, None) }
            .map_err(|e| format!("{e:?}"))?;
        let queue = Arc::new(Mutex::new(unsafe { device.get_device_queue(family, 0) }));
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let owner = VkOwner::Owned(Box::new(OwnedVulkan { _entry: entry, instance, device }));
        Self::init(
            window,
            owner,
            surface_loader,
            surface,
            physical,
            family,
            queue,
            memory_properties,
            uncapped,
        )
    }

    /// Creates a presenter sharing `context`'s Vulkan instance, device, and graphics queue
    /// for zero-copy presentation of [`av2_gpu::Picture`] buffers.
    #[cfg(feature = "gpu")]
    pub fn with_context(
        window: &Window,
        context: Arc<av2_gpu::Context>,
        uncapped: bool,
    ) -> Result<Self, String> {
        let surface = create_surface(context.entry(), context.instance(), window)?;
        let surface_loader = khr::surface::Instance::new(context.entry(), context.instance());
        let physical = context.physical_device();
        let (family, queue) = context.graphics_queue();
        let present = unsafe {
            surface_loader.get_physical_device_surface_support(physical, family, surface)
        }
        .map_err(|e| format!("{e:?}"))?;
        if !present {
            unsafe { surface_loader.destroy_surface(surface, None) };
            return Err("shared GPU queue does not support surface presentation".into());
        }
        let memory_properties = context.memory_properties();
        let owner = VkOwner::Shared(context);
        Self::init(
            window,
            owner,
            surface_loader,
            surface,
            physical,
            family,
            queue,
            memory_properties,
            uncapped,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn init(
        window: &Window,
        owner: VkOwner,
        surface_loader: khr::surface::Instance,
        surface: vk::SurfaceKHR,
        physical: vk::PhysicalDevice,
        family: u32,
        queue: Arc<Mutex<vk::Queue>>,
        memory_properties: vk::PhysicalDeviceMemoryProperties,
        uncapped: bool,
    ) -> Result<Self, String> {
        let device = owner.device().clone();
        let swapchain_loader = khr::swapchain::Device::new(owner.instance(), &device);

        let descriptor_set_layout = create_descriptor_set_layout(&device)?;
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&[
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(3),
                ]),
                None,
            )
        }
        .map_err(|e| format!("{e:?}"))?;
        let set_layouts = [descriptor_set_layout];
        let descriptor_set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| format!("{e:?}"))?
        .into_iter()
        .next()
        .unwrap();
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| format!("{e:?}"))?;
        let command_buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("{e:?}"))?[0];
        let semaphore =
            || unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) };
        let image_available = semaphore().map_err(|e| format!("{e:?}"))?;
        let render_finished = semaphore().map_err(|e| format!("{e:?}"))?;
        let fence = unsafe {
            device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        }
        .map_err(|e| format!("{e:?}"))?;

        let mut planes = Vec::new();
        for _ in 0..3 {
            planes.push(PlaneBuffer::new(&device, memory_properties));
        }
        // The chroma buffers must exist even for monochrome frames.
        for plane in &mut planes[1..] {
            plane.ensure(4).map_err(|e| format!("{e:?}"))?;
        }

        let mut presenter = Self {
            owner,
            surface_loader,
            surface,
            swapchain_loader,
            queue,
            physical,
            swapchain: vk::SwapchainKHR::null(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            views: Vec::new(),
            framebuffers: Vec::new(),
            render_pass: vk::RenderPass::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            descriptor_set_layout,
            descriptor_pool,
            descriptor_set,
            command_pool,
            command_buffer,
            image_available,
            render_finished,
            fence,
            planes,
            uncapped,
            #[cfg(feature = "gpu")]
            in_flight_picture: None,
        };
        let size = window.inner_size();
        presenter.recreate_swapchain(size.width.max(1), size.height.max(1))?;
        Ok(presenter)
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        let device = self.owner.device();
        unsafe {
            {
                let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                device.queue_wait_idle(*queue).map_err(|e| format!("{e:?}"))?;
            }
            for framebuffer in self.framebuffers.drain(..) {
                device.destroy_framebuffer(framebuffer, None);
            }
            for view in self.views.drain(..) {
                device.destroy_image_view(view, None);
            }
            // The old swapchain must stay alive until the new one is created with it
            // as old_swapchain.
            let old = self.swapchain;
            let capabilities = self
                .surface_loader
                .get_physical_device_surface_capabilities(self.physical, self.surface)
                .map_err(|e| format!("{e:?}"))?;
            let formats = self
                .surface_loader
                .get_physical_device_surface_formats(self.physical, self.surface)
                .map_err(|e| format!("{e:?}"))?;
            let surface_format = formats
                .iter()
                .find(|f| {
                    f.format == vk::Format::B8G8R8A8_UNORM
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
                .or_else(|| formats.first())
                .copied()
                .ok_or("no surface formats")?;
            let vk::SurfaceFormatKHR { format, color_space } = surface_format;
            let extent = if capabilities.current_extent.width != u32::MAX {
                capabilities.current_extent
            } else {
                vk::Extent2D::default()
                    .width(width.clamp(
                        capabilities.min_image_extent.width,
                        capabilities.max_image_extent.width,
                    ))
                    .height(height.clamp(
                        capabilities.min_image_extent.height,
                        capabilities.max_image_extent.height,
                    ))
            };
            let mut count = capabilities.min_image_count + 1;
            if capabilities.max_image_count > 0 {
                count = count.min(capabilities.max_image_count);
            }
            let present_mode = if self.uncapped {
                let modes = self
                    .surface_loader
                    .get_physical_device_surface_present_modes(self.physical, self.surface)
                    .map_err(|e| format!("{e:?}"))?;
                if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
                    vk::PresentModeKHR::IMMEDIATE
                } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                    vk::PresentModeKHR::MAILBOX
                } else {
                    vk::PresentModeKHR::FIFO
                }
            } else {
                vk::PresentModeKHR::FIFO
            };
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(format)
                .image_color_space(color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(capabilities.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(present_mode)
                .clipped(true)
                .old_swapchain(old);
            let swapchain = self
                .swapchain_loader
                .create_swapchain(&info, None)
                .map_err(|e| format!("{e:?}"))?;
            if old != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(old, None);
            }
            self.swapchain = swapchain;
            self.extent = extent;
            let images = self
                .swapchain_loader
                .get_swapchain_images(swapchain)
                .map_err(|e| format!("{e:?}"))?;
            self.views = images
                .iter()
                .map(|&image| {
                    device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .level_count(1)
                                    .layer_count(1),
                            ),
                        None,
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("{e:?}"))?;
            // The render pass and the pipeline must use the swapchain format.
            if self.format != format || self.render_pass == vk::RenderPass::null() {
                if self.pipeline != vk::Pipeline::null() {
                    device.destroy_pipeline(self.pipeline, None);
                    self.pipeline = vk::Pipeline::null();
                }
                if self.pipeline_layout != vk::PipelineLayout::null() {
                    device.destroy_pipeline_layout(self.pipeline_layout, None);
                    self.pipeline_layout = vk::PipelineLayout::null();
                }
                if self.render_pass != vk::RenderPass::null() {
                    device.destroy_render_pass(self.render_pass, None);
                }
                self.render_pass = create_render_pass(device, format)?;
                let (pipeline_layout, pipeline) =
                    create_pipeline(device, self.render_pass, self.descriptor_set_layout)?;
                self.pipeline_layout = pipeline_layout;
                self.pipeline = pipeline;
                self.format = format;
            }
            self.framebuffers = self
                .views
                .iter()
                .map(|&view| {
                    device.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(self.render_pass)
                            .attachments(&[view])
                            .width(extent.width)
                            .height(extent.height)
                            .layers(1),
                        None,
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }

    /// Uploads `frame` and presents it, recreating the swapchain on resize.
    pub fn show(&mut self, frame: &Frame, window: &Window) -> Result<(), String> {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        if size.width != self.extent.width || size.height != self.extent.height {
            self.recreate_swapchain(size.width, size.height)?;
        }

        // Wait before uploading or updating descriptors so no in-flight draw reads them.
        unsafe {
            self.owner
                .device()
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("{e:?}"))?;
        }
        #[cfg(feature = "gpu")]
        {
            self.in_flight_picture = None;
        }

        let mut used = [0u64; 3];
        for (i, plane) in frame.planes.iter().enumerate() {
            self.planes[i].upload(&plane.data).map_err(|e| format!("{e:?}"))?;
            used[i] = plane.data.len() as u64 * 2;
        }
        let buffer_infos: [vk::DescriptorBufferInfo; 3] = std::array::from_fn(|i| {
            vk::DescriptorBufferInfo::default()
                .buffer(self.planes[i].buffer)
                .offset(0)
                .range(used[i].max(4))
        });
        let writes: [vk::WriteDescriptorSet; 3] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buffer_infos[i]))
        });
        unsafe { self.owner.device().update_descriptor_sets(&writes, &[]) };

        let area = frame.visible();
        let start = |i: usize| {
            let ss = if i > 0 { frame.chroma_format.subsampling() } else { (0, 0) };
            frame.planes.get(i).map_or(0, |p| area.in_plane(ss, p.stride).0 as i32)
        };
        let strides = |i: usize| frame.planes.get(i).map_or(0, |p| p.stride as i32);
        let pc = PushConstants {
            stride: [strides(0), strides(1), strides(2), 0],
            offset: [start(0), start(1), start(2), 0],
            size_fmt: [
                area.width as i32,
                area.height as i32,
                frame.bit_depth as i32,
                layout_code(frame.chroma_format),
            ],
            color: [
                i32::from(frame.color.matrix_coefficients),
                i32::from(frame.color.full_range),
                i32::from(frame.color.transfer_characteristics),
                i32::from(frame.color.color_primaries),
            ],
        };
        self.present_with_retry(window, &pc, false, frame.sar)
    }

    /// Presents a GPU-decoded picture directly without copying through host memory.
    #[cfg(feature = "gpu")]
    pub fn show_gpu(
        &mut self,
        picture: &Arc<av2_gpu::Picture>,
        window: &Window,
    ) -> Result<(), String> {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        if size.width != self.extent.width || size.height != self.extent.height {
            self.recreate_swapchain(size.width, size.height)?;
        }

        unsafe {
            self.owner
                .device()
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("{e:?}"))?;
        }
        self.in_flight_picture = None;
        picture.wait_ready().map_err(|e| e.to_string())?;

        let raw = picture.raw_buffer();
        let buffer_infos: [vk::DescriptorBufferInfo; 3] = std::array::from_fn(|_| {
            vk::DescriptorBufferInfo::default().buffer(raw).offset(0).range(vk::WHOLE_SIZE)
        });
        let writes: [vk::WriteDescriptorSet; 3] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buffer_infos[i]))
        });
        unsafe { self.owner.device().update_descriptor_sets(&writes, &[]) };

        let (strides, offsets) = picture.plane_strides_and_offsets();
        let area = picture.visible();
        let start = |i: usize| {
            let ss = if i > 0 { picture.chroma_format.subsampling() } else { (0, 0) };
            offsets[i] + area.in_plane(ss, strides[i] as usize).0 as i32
        };
        let pc = PushConstants {
            stride: [strides[0], strides[1], strides[2], 0],
            offset: [start(0), start(1), start(2), 0],
            size_fmt: [
                area.width as i32,
                area.height as i32,
                picture.bit_depth as i32,
                layout_code(picture.chroma_format),
            ],
            color: [
                i32::from(picture.color.matrix_coefficients),
                i32::from(picture.color.full_range),
                i32::from(picture.color.transfer_characteristics),
                i32::from(picture.color.color_primaries),
            ],
        };
        self.present_with_retry(window, &pc, true, picture.sar)?;
        self.in_flight_picture = Some(picture.clone());
        Ok(())
    }

    fn present_with_retry(
        &mut self,
        window: &Window,
        pc: &PushConstants,
        compute_barrier: bool,
        sar: Option<(u32, u32)>,
    ) -> Result<(), String> {
        for _ in 0..2 {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return Ok(());
            }
            if self.record_and_present(size, pc, compute_barrier, sar)? {
                break;
            }
        }
        Ok(())
    }

    fn record_and_present(
        &mut self,
        size: winit::dpi::PhysicalSize<u32>,
        pc: &PushConstants,
        compute_barrier: bool,
        sar: Option<(u32, u32)>,
    ) -> Result<bool, String> {
        let device = self.owner.device();
        let pc_bytes = unsafe {
            std::slice::from_raw_parts(
                pc as *const PushConstants as *const u8,
                std::mem::size_of::<PushConstants>(),
            )
        };
        unsafe {
            let index = match self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available,
                vk::Fence::null(),
            ) {
                Ok((index, _)) => index,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.recreate_swapchain(size.width, size.height)?;
                    return Ok(false);
                }
                Err(e) => return Err(format!("{e:?}")),
            };
            device.reset_fences(&[self.fence]).map_err(|e| format!("{e:?}"))?;
            let extent = self.extent;
            let command_buffer = self.command_buffer;
            device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("{e:?}"))?;
            if compute_barrier {
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
            let clear_values = [vk::ClearValue::default()];
            let render_area = vk::Rect2D::default().extent(extent);
            device.cmd_begin_render_pass(
                command_buffer,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(self.framebuffers[index as usize])
                    .render_area(render_area)
                    .clear_values(&clear_values),
                vk::SubpassContents::INLINE,
            );
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            let (viewport, scissor) = fit_viewport(extent, pc.size_fmt[0], pc.size_fmt[1], sar);
            let viewports = [viewport];
            device.cmd_set_viewport(command_buffer, 0, &viewports);
            let scissors = [scissor];
            device.cmd_set_scissor(command_buffer, 0, &scissors);
            device.cmd_push_constants(
                command_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                pc_bytes,
            );
            let descriptor_sets = [self.descriptor_set];
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &descriptor_sets,
                &[],
            );
            device.cmd_draw(command_buffer, 3, 1, 0, 0);
            device.cmd_end_render_pass(command_buffer);
            device.end_command_buffer(command_buffer).map_err(|e| format!("{e:?}"))?;

            let wait_semaphores = [self.image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let command_buffers = [command_buffer];
            let signal_semaphores = [self.render_finished];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&command_buffers)
                .signal_semaphores(&signal_semaphores);
            let submits = [submit];
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            device.queue_submit(*queue, &submits, self.fence).map_err(|e| format!("{e:?}"))?;
            let present_waits = [self.render_finished];
            let swapchains = [self.swapchain];
            let image_indices = [index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&present_waits)
                .swapchains(&swapchains)
                .image_indices(&image_indices);
            match self.swapchain_loader.queue_present(*queue, &present) {
                Ok(_)
                | Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
                | Err(vk::Result::SUBOPTIMAL_KHR) => Ok(true),
                Err(e) => Err(format!("{e:?}")),
            }
        }
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        let device = self.owner.device();
        unsafe {
            {
                let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                let _ = device.queue_wait_idle(*queue);
            }
            // The plane buffers and in-flight GPU picture use the device, so drop them first.
            #[cfg(feature = "gpu")]
            {
                self.in_flight_picture = None;
            }
            self.planes.clear();
            for framebuffer in self.framebuffers.drain(..) {
                device.destroy_framebuffer(framebuffer, None);
            }
            for view in self.views.drain(..) {
                device.destroy_image_view(view, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            }
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_semaphore(self.image_available, None);
            device.destroy_semaphore(self.render_finished, None);
            device.destroy_fence(self.fence, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.render_pass != vk::RenderPass::null() {
                device.destroy_render_pass(self.render_pass, None);
            }
            self.surface_loader.destroy_surface(self.surface, None);
            match &self.owner {
                VkOwner::Owned(owned) => {
                    owned.device.destroy_device(None);
                    owned.instance.destroy_instance(None);
                }
                #[cfg(feature = "gpu")]
                VkOwner::Shared(_) => {}
            }
        }
    }
}

fn create_render_pass(device: &ash::Device, format: vk::Format) -> Result<vk::RenderPass, String> {
    unsafe {
        let attachment = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);
        let color = vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let color_attachments = [color];
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_attachments);
        let subpasses = [subpass];
        let dependency = vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
        let attachments = [attachment];
        let dependencies = [dependency];
        device
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&dependencies),
                None,
            )
            .map_err(|e| format!("{e:?}"))
    }
}

fn create_descriptor_set_layout(device: &ash::Device) -> Result<vk::DescriptorSetLayout, String> {
    let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..3)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        })
        .collect();
    unsafe {
        device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|e| format!("{e:?}"))
    }
}

fn create_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = device
            .create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv_words(BLIT_SPV)),
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        let frag = device
            .create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv_words(YUV_SPV)),
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(
                vk::ColorComponentFlags::R
                    | vk::ColorComponentFlags::G
                    | vk::ColorComponentFlags::B
                    | vk::ColorComponentFlags::A,
            );
        let blend_attachments = [color_blend_attachment];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<PushConstants>() as u32);
        let set_layouts = [descriptor_set_layout];
        let push_ranges = [push];
        let pipeline_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0);
        let pipelines = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .map_err(|(_, e)| format!("{e:?}"))?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((pipeline_layout, pipelines[0]))
    }
}
