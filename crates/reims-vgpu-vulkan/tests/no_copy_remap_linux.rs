//! Measured on Linux, as `no_copy_remap.rs` measures on macOS against Metal: what a no-copy
//! buffer's GPU work reads and writes once other pages are mapped over its range, untold
//! (`HostVm::remap_shared_overwrite`, `mmap(MAP_FIXED)` of their file). Metal wires the pages as it
//! makes the buffer, so its GPU keeps reading and writing them. The runtime imports the pages as
//! it makes the buffer too, and what the import keeps depends on how it imported them, which the
//! device decides and the tests read from the runtime's counts ([`Path`]):
//! - **Dma-bufs of the pages**, where the device refuses their pointer (RADV refuses any page with
//!   a file behind it): the dma-buf pinned the file's pages, so the GPU reads and fills the old
//!   pages, which the range no longer shows, on any driver. Measured on the Radeon 780M and the RX
//!   7900 XTX (RADV, Mesa 26.2.4, Linux 7.2.9), 2026-10-22.
//! - **Their pointer** (`VK_EXT_external_memory_host`): the driver's. NVIDIA's import keeps the
//!   pages it was made over: the GPU reads and fills the old pages, whether the range was ever
//!   touched, and whether or not the GPU used the buffer before the remap (an RTX 5080 Laptop GPU,
//!   NVIDIA 615.71.09, Linux 7.2, 2026-10-22). Lavapipe binds the host address itself (Mesa
//!   25.2.8, `lvp_AllocateMemory` and `llvmpipe_resource_bind_backing`), so its copies and fills
//!   reach the new pages. The runtime's `tests::pointer_residency` checks this independently.
//!   These are driver observations, not Vulkan guarantees: `HostMemory::new` forbids replacing
//!   pages under a live buffer. The runtime checks the cost of holding idle imports, not which
//!   pages a kept import sees. [`unmeasured`] preserves the exclusions for idle release and for
//!   devices refusing file pointers (mapping a file under RADV's anonymous userptr can lose the
//!   device).
//!
//! The library's own unmaps wait for the imports over their pages (`crate::remap`'s `UnmapHold`),
//! so these measure the ground `crate::remap`'s docs give for pages the library does not unmap.
//!
//! A buffer made after such a remap, over exactly the bytes of a live one the GPU used, takes the
//! new pages where the runtime was told of the remap: by the platform's VM
//! (`VulkanPlatform::vm`), or by the host's blocks the platform wraps (`Platform::host_blocks`).
//! Untold, it lies in the live one's import, over the old pages where that import keeps them.
//! Check the reports and fresh imports independently: on lavapipe the bytes alone cannot tell
//! the two paths apart.
//!
//! On Linux a view can be made only of pages with a file behind them (`os::linux::vm`), so every
//! range remapped here comes from the platform's `allocate_aliasable`, and the remaps no one is
//! told of are made through the OS's VM alone (`os::OsVm`), which reports nothing.

#![cfg(target_os = "linux")]
// The proof that a command buffer's result is well-formed walks the runtime's types for `Send` and
// `Sync`, deeper than rustc's default limit of 128, as in the library (`src/lib.rs`).
#![recursion_limit = "256"]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    missing_docs,
    unsafe_code
)]

use std::ptr::NonNull;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use metal2vulkan::device::HostPageTexturePolicy;
use metal2vulkan::vk::DriverId;
use reims_vgpu_core::host::{HostBlocks, HostPtr, HostTask, PhysicalMemoryRange};
use reims_vgpu_core::platform::blit::{BlitCmd, BlitEncoder};
use reims_vgpu_core::platform::command::{CommandBuffer, CommandQueue};
use reims_vgpu_core::platform::device::{GpuDevice, NoCopyDeallocator};
use reims_vgpu_core::platform::os::vm::HostVm;
use reims_vgpu_core::platform::resource::Buffer;
use reims_vgpu_core::platform::types::{CommandBufferStatus, NsRange};
use reims_vgpu_core::platform::{HostRange, Platform};
use reims_vgpu_core::raise::OnFault;
use reims_vgpu_core::sync::Mutex;
use reims_vgpu_core::tasks::launcher::{HostSide, ServiceLink, TaskLauncher};
use reims_vgpu_vulkan::VulkanPlatform;
use reims_vgpu_vulkan::os::OsVm;
use reims_vgpu_vulkan::remap::{VulkanVm, wait_unimported};

type P = VulkanPlatform;
type Device = <P as Platform>::Device;
type BufferOf = <P as Platform>::Buffer;

const LEN: u64 = 0x8000;

/// The device's import counters are process-wide. Keep other tests and the device's own
/// startup imports out of the intervals we count.
static MEASURING: Mutex<()> = Mutex::new(());

fn device() -> Device {
    let dev = VulkanPlatform::system_default_device().unwrap();
    let wait = Duration::from_secs(30);
    assert!(dev.raw.settle_submit_checks(wait));
    if dev.raw.compile_device().policy().host_page_textures == HostPageTexturePolicy::InPlace {
        assert!(dev.raw.settle_in_place_checks(wait));
    }
    eprintln!(
        "driver {:?}, releases idle pointer imports: {}",
        dev.raw.properties().description.driver_id,
        dev.raw.releases_idle_pointer_imports()
    );
    dev
}

/// A launcher no test launches through.
struct NoLauncher;

impl TaskLauncher<P> for NoLauncher {
    fn launch(&self, _: &Arc<P>, _: Arc<dyn HostSide<P>>) -> Arc<dyn ServiceLink<P>> {
        panic!("no task is launched in these tests")
    }
}

/// A fresh range of `LEN` bytes a view can be made of, every one `byte`.
fn region(byte: u8) -> HostPtr {
    let p = VulkanVm::new().allocate_aliasable(LEN).unwrap();
    // SAFETY: `p..p + LEN` was just allocated, readable and writable.
    unsafe { std::ptr::write_bytes(p.as_ptr::<u8>(), byte, usize::try_from(LEN).unwrap()) };
    p
}

/// The first and last bytes at `p`.
fn ends(p: HostPtr) -> [u8; 2] {
    let last = usize::try_from(LEN - 1).unwrap();
    // SAFETY: `p..p + LEN` is a live mapping.
    unsafe { [*p.as_ptr::<u8>(), *p.as_ptr::<u8>().add(last)] }
}

/// The GPU's copy of `src`'s first and last bytes, then a GPU fill of `src` with `fill`.
fn gpu_read_then_fill(dev: &Device, src: &BufferOf, fill: u8) -> [u8; 2] {
    let out = dev
        .new_buffer_of_length(OnFault::Return, LEN, 0)
        .unwrap()
        .unwrap();
    let cb = dev
        .new_command_queue()
        .unwrap()
        .command_buffer(OnFault::Return)
        .unwrap()
        .unwrap();
    let e = cb.blit_encoder(OnFault::Return).unwrap().unwrap();
    let copy = BlitCmd::CopyBufferToBuffer {
        source_buffer: Some(src),
        source_offset: 0,
        destination_buffer: Some(&out),
        destination_offset: 0,
        size: LEN,
    };
    let range = NsRange::new(0, LEN);
    for cmd in [
        copy,
        BlitCmd::FillBuffer {
            buffer: src,
            range,
            value: fill,
        },
        BlitCmd::EndEncoding,
    ] {
        e.encode(OnFault::Return, cmd).unwrap();
    }
    cb.commit(OnFault::Return).unwrap();
    cb.wait_until_completed(OnFault::Return).unwrap();
    assert_eq!(
        cb.status(),
        CommandBufferStatus::COMPLETED,
        "{:?}",
        cb.error()
    );
    ends(out.contents())
}

/// How the runtime imported a no-copy buffer's pages (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    /// By their pointer.
    Pointer,
    /// As dma-bufs of them, where the device refused their pointer.
    DmaBuf,
}

/// The device's imports by pointer and dma-buf, and copies made instead of importing.
/// Counts that only grow, as the runtime may free an earlier buffer's import on a handler thread
/// meanwhile, after its deallocator ran.
fn imports_made(dev: &Device) -> (u64, u64, u64) {
    let counts = dev.raw.work_counts();
    (
        counts.host_pointer_imports_made,
        counts.dma_buf_imports,
        counts.copied_host_buffers_made,
    )
}

/// Whether `dev` imports a file's pages by their pointer: a no-copy buffer over a fresh range a
/// view can be made of, made and let go of.
fn files_by_pointer(dev: &Device) -> bool {
    let va = region(0);
    let (buffer, gone, path) = no_copy(dev, va);
    drop(buffer);
    released(va, &[gone]);
    assert!(OsVm::new().deallocate(va, LEN).is_success());
    path.unwrap() == Path::Pointer
}

/// Why the original import cannot be tested. Lavapipe reaches the new pages by address
/// whether it keeps the import or makes it again.
fn unmeasured(dev: &Device, path: Path) -> Option<&'static str> {
    match path {
        Path::DmaBuf => None,
        Path::Pointer if follows_address(dev.raw.properties().description.driver_id, path) => {
            assert!(
                files_by_pointer(dev),
                "lavapipe must import the file by pointer"
            );
            None
        }
        Path::Pointer if dev.raw.releases_idle_pointer_imports() => Some(
            "the device releases an idle pointer import and imports the pages again at the \
             buffer's next use",
        ),
        Path::Pointer if !files_by_pointer(dev) => Some(
            "the device refuses a file's pages by their pointer, and fails its later submissions \
             where a file's pages lie under a pointer import",
        ),
        Path::Pointer => None,
    }
}

/// A no-copy buffer over `va..va + LEN` whose deallocator says so on the answer's receiver, and
/// how the runtime imported its pages: `None` where it lies in a live import.
fn no_copy(dev: &Device, va: HostPtr) -> (BufferOf, mpsc::Receiver<()>, Option<Path>) {
    let (released, gone) = mpsc::channel();
    let deallocator: NoCopyDeallocator = Box::new(move || {
        let _ = released.send(());
    });
    // SAFETY: `va..va + LEN` stays mapped and readable until the buffer's deallocator runs: each
    // caller waits for the import to go before deallocating. The live-remap diagnostics break
    // the runtime's same-backing rule on purpose, replacing the mapping at the same address
    // with no command in flight.
    let range = unsafe { HostRange::new(va, LEN) };
    let before = imports_made(dev);
    let buffer = dev
        .new_buffer_over_host_memory(OnFault::Return, range, 0, Some(deallocator))
        .unwrap()
        .unwrap();
    let after = imports_made(dev);
    assert_eq!(before.2, after.2, "a copy is not an import");
    let path = match (after.0 > before.0, after.1 > before.1) {
        (true, false) => Some(Path::Pointer),
        (false, true) => Some(Path::DmaBuf),
        (false, false) => None,
        (true, true) => panic!("ambiguous import: {before:?} -> {after:?}"),
    };
    (buffer, gone, path)
}

/// The deallocators ran and the runtime freed the imports before the test unmaps the range.
fn released(va: HostPtr, gone: &[mpsc::Receiver<()>]) {
    for gone in gone {
        assert_eq!(
            gone.recv_timeout(Duration::from_secs(10)),
            Ok(()),
            "the buffer's deallocator ran"
        );
    }
    assert!(wait_unimported(
        NonNull::new(va.as_ptr()).unwrap(),
        LEN,
        Duration::from_secs(10)
    ));
}

/// What the GPU sees of a no-copy buffer over `va` (`LEN` bytes) with other pages of `0xe5`
/// remapped over `va`, untold, after `before` ran on the buffer: the first and last bytes it
/// copies out of the buffer, then, after it fills the buffer with `0x7c`, those of `va` and of the
/// new pages; no remap where that is not measured under the buffer's import
/// ([`unmeasured`], said on stderr with `label`). Both ranges are deallocated once the buffer's
/// deallocator ran.
fn remapped(dev: &Device, label: &str, va: HostPtr, old: u8, before: impl Fn(&BufferOf)) {
    let vm = OsVm::new();
    let (buffer, gone, path) = no_copy(dev, va);
    let path = path.unwrap();
    before(&buffer);
    let new = region(0xe5);
    let seen = match unmeasured(dev, path) {
        Some(why) => {
            eprintln!("{label}: not remapped under its import ({path:?}): {why}");
            None
        }
        None => {
            let reports = dev.raw.work_counts().host_remaps_over_imports;
            vm.remap_shared_overwrite(va, new, LEN).unwrap();
            assert_eq!(
                dev.raw.work_counts().host_remaps_over_imports,
                reports,
                "{label}"
            );
            assert_eq!(ends(va), [0xe5; 2], "the CPU sees the new pages");
            let read = gpu_read_then_fill(dev, &buffer, 0x7c);
            Some([read, ends(va), ends(new)])
        }
    };
    drop(buffer);
    released(va, &[gone]);
    for mapping in [va, new] {
        assert!(vm.deallocate(mapping, LEN).is_success());
    }
    if let Some(seen) = seen {
        eprintln!("{label}: {path:?}, untold, {seen:x?}");
        assert_eq!(
            seen,
            untold(dev.raw.properties().description.driver_id, path, old),
            "{label}: {path:?}"
        );
    }
}

/// The GPU reads the old pages (`old`), and fills them where the range no longer shows them.
fn not_seen(old: u8) -> [[u8; 2]; 3] {
    [[old; 2], [0xe5; 2], [0xe5; 2]]
}

/// The GPU reads the new pages, and fills them, which the range and the new mapping show.
const SEEN: [[u8; 2]; 3] = [[0xe5; 2], [0x7c; 2], [0x7c; 2]];

fn follows_address(driver: Option<DriverId>, path: Path) -> bool {
    path == Path::Pointer && driver == Some(DriverId::MESA_LLVMPIPE)
}

fn untold(driver: Option<DriverId>, path: Path, old: u8) -> [[u8; 2]; 3] {
    if follows_address(driver, path) {
        SEEN
    } else {
        not_seen(old)
    }
}

/// Only the measured pointer path uses the new-page expectation.
#[test]
fn only_lavapipe_pointer_imports_expect_the_replacement_pages() {
    let lvp = Some(DriverId::MESA_LLVMPIPE);
    assert_eq!(untold(lvp, Path::Pointer, 0xa1), SEEN);
    for (driver, path) in [
        (lvp, Path::DmaBuf),
        (Some(DriverId::NVIDIA_PROPRIETARY), Path::Pointer),
        (Some(DriverId::MESA_RADV), Path::DmaBuf),
        (None, Path::Pointer),
    ] {
        for old in [0, 0xa1, 0xc3] {
            assert_eq!(untold(driver, path, old), [[old; 2], [0xe5; 2], [0xe5; 2]]);
        }
    }
}

/// With no live import at the remap, every driver must read and fill the replacement pages
/// and leave the original file alone, even without notification.
#[test]
fn a_remap_after_release_changes_only_the_new_pages() {
    let _measuring = MEASURING.lock();
    let dev = device();
    let vm = OsVm::new();
    let va = vm.allocate_anywhere(LEN).unwrap();
    let old = region(0xa1);
    let new = region(0xe5);
    for (pages, expected, fill) in [(old, 0xa1, 0xc3), (new, 0xe5, 0x7c)] {
        vm.remap_shared_overwrite(va, pages, LEN).unwrap();
        let (buffer, gone, path) = no_copy(&dev, va);
        assert!(path.is_some(), "a fresh import");
        assert_eq!(gpu_read_then_fill(&dev, &buffer, fill), [expected; 2]);
        assert_eq!(ends(va), [fill; 2]);
        assert_eq!(ends(pages), [fill; 2]);
        assert_eq!(gone.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert!(!wait_unimported(
            NonNull::new(va.as_ptr()).unwrap(),
            LEN,
            Duration::ZERO
        ));
        drop(buffer);
        released(va, &[gone]);
    }
    assert_eq!(ends(old), [0xc3; 2]);
    for mapping in [va, old, new] {
        assert!(vm.deallocate(mapping, LEN).is_success());
    }
}

/// Untouched, CPU-touched, and GPU-used file pages. The fork's `allocate_anywhere` also
/// creates a shared memfd. Check the old pages for pinned imports and the new ones on lavapipe.
#[test]
fn a_no_copy_buffer_keeps_the_pages_it_was_made_over() {
    let _measuring = MEASURING.lock();
    let dev = device();
    let untouched = OsVm::new().allocate_anywhere(LEN).unwrap();
    remapped(&dev, "untouched", untouched, 0, |_| ());
    remapped(&dev, "touched", region(0xa1), 0xa1, |_| ());
    remapped(&dev, "used by the GPU", region(0xc3), 0xc3, |b| {
        assert_eq!(gpu_read_then_fill(&dev, b, 0xc3), [0xc3; 2]);
    });
}

struct After {
    seen: [[u8; 2]; 3],
    first: Path,
    second: Option<Path>,
    reports: u64,
}

/// What the GPU sees of a buffer B made over `va` (`LEN` bytes of `0xa1`) after `remap` put other
/// pages of `0xe5` there, while a buffer A made over the same bytes before, which the GPU read
/// and then filled with `0xc3`, lives: B's first and last bytes copied out, then, after the GPU
/// fills B with `0x7c`, those of `va` and of the new pages. Count reports touching A's import
/// and check whether B required a fresh import.
fn made_after(dev: &Device, va: HostPtr, remap: impl FnOnce() -> HostPtr) -> After {
    let (a, a_gone, path) = no_copy(dev, va);
    assert_eq!(gpu_read_then_fill(dev, &a, 0xc3), [0xa1; 2]);
    assert_eq!(ends(va), [0xc3; 2]);
    let before = dev.raw.work_counts().host_remaps_over_imports;
    let new = remap();
    let reports = dev.raw.work_counts().host_remaps_over_imports - before;
    assert_eq!(ends(va), [0xe5; 2], "the CPU sees the new pages");
    let (b, b_gone, second) = no_copy(dev, va);
    let seen = [gpu_read_then_fill(dev, &b, 0x7c), ends(va), ends(new)];
    drop((b, a));
    released(va, &[b_gone, a_gone]);
    assert!(OsVm::new().deallocate(new, LEN).is_success());
    After {
        seen,
        first: path.unwrap(),
        second,
        reports,
    }
}

/// [`made_after`] a remap through `vm`.
fn made_after_a_remap(dev: &Device, vm: &dyn HostVm) -> After {
    let va = region(0xa1);
    let seen = made_after(dev, va, || {
        let new = region(0xe5);
        vm.remap_shared_overwrite(va, new, LEN).unwrap();
        new
    });
    assert!(vm.deallocate(va, LEN).is_success());
    seen
}

/// Host blocks that do the mapping work as a host does, with the OS's VM of their own:
/// `createTask` reserves the task's range, `mapMemory` remaps each range's pages, whose
/// `physicalAddress` is here the host address of pages to share, from the task's base plus the
/// offset on, `unmapMemory` puts fresh zero pages over its range, and `destroyTask` deallocates
/// the task's range.
fn host_blocks() -> HostBlocks {
    let task: Arc<Mutex<(HostPtr, u64)>> = Arc::default();
    let (t, vm) = (Arc::clone(&task), OsVm::new());
    let create = move |size, base: &mut HostPtr| {
        *base = vm.allocate_anywhere(size).unwrap();
        *t.lock() = (*base, size);
        HostTask::from_addr(1)
    };
    let (t, vm) = (Arc::clone(&task), OsVm::new());
    let destroy = move |_| {
        let (base, size) = *t.lock();
        assert!(vm.deallocate(base, size).is_success());
    };
    let (t, vm) = (Arc::clone(&task), OsVm::new());
    let map = move |_, count: u32, offset: u64, _, ranges: &[PhysicalMemoryRange]| {
        let mut at = t.lock().0.wrapping_add(offset);
        for r in &ranges[..usize::try_from(count).unwrap()] {
            let src = HostPtr::from_addr(usize::try_from(r.physical_address).unwrap());
            vm.remap_shared_overwrite(at, src, r.physical_length)
                .unwrap();
            at = at.wrapping_add(r.physical_length);
        }
        true
    };
    let (t, vm) = (Arc::clone(&task), OsVm::new());
    let unmap = move |_, offset: u64, length| {
        let at = t.lock().0.wrapping_add(offset);
        vm.allocate_fixed_overwrite(at, length).is_ok()
    };
    HostBlocks {
        create_task: Some(Arc::new(create)),
        destroy_task: Some(Arc::new(destroy)),
        map_memory: Some(Arc::new(map)),
        unmap_memory: Some(Arc::new(unmap)),
        ..HostBlocks::default()
    }
}

/// [`made_after`] the host's blocks unmapped the task's first `LEN` bytes and mapped other pages
/// there, through `blocks` (the host's, or what the platform answered for them).
fn made_after_the_host_remaps(dev: &Device, blocks: &HostBlocks) -> After {
    let (create, destroy) = (blocks.create_task.as_ref(), blocks.destroy_task.as_ref());
    let (map, unmap) = (blocks.map_memory.as_ref(), blocks.unmap_memory.as_ref());
    let pages = |at: HostPtr| PhysicalMemoryRange {
        physical_address: at.addr().try_into().unwrap(),
        physical_length: LEN,
    };
    let mut base = HostPtr::NULL;
    let task = create.unwrap()(4 * LEN, &mut base);
    let old = region(0xa1);
    assert!(map.unwrap()(task, 1, 0, false, &[pages(old)]));
    let seen = made_after(dev, base, || {
        assert!(unmap.unwrap()(task, 0, LEN));
        let new = region(0xe5);
        assert!(map.unwrap()(task, 1, 0, false, &[pages(new)]));
        new
    });
    destroy.unwrap()(task);
    assert!(OsVm::new().deallocate(old, LEN).is_success());
    seen
}

/// A buffer made over the bytes of a live one after a remap there takes the new pages where the
/// runtime was told of it, by the platform's VM or the host's blocks the platform wraps; untold,
/// it lies in the live one's import, even where that import follows the address.
#[test]
fn a_buffer_made_after_a_remap_the_runtime_was_told_of_takes_the_new_pages() {
    let _measuring = MEASURING.lock();
    let dev = device();
    let p = VulkanPlatform::new(Box::new(NoLauncher));
    let blocks = p.host_blocks(host_blocks());
    let cases = [
        ("platform VM", 1, made_after_a_remap(&dev, p.vm())),
        (
            "wrapped unmap and map",
            2,
            made_after_the_host_remaps(&dev, &blocks),
        ),
        ("the OS's VM", 0, made_after_a_remap(&dev, &OsVm::new())),
        (
            "the host's blocks",
            0,
            made_after_the_host_remaps(&dev, &host_blocks()),
        ),
    ];
    for (label, expected_reports, after) in cases {
        let After {
            seen,
            first,
            second,
            reports,
        } = after;
        eprintln!("{label}: {first:?}, reports={reports}, second import {second:?}, {seen:x?}");
        assert_eq!(reports, expected_reports, "{label}: reports touching A");
        assert_eq!(
            second.is_some(),
            expected_reports != 0,
            "{label}: fresh import for B"
        );
        if expected_reports != 0 {
            assert_eq!(seen, SEEN, "{label}");
        } else if let Some(why) = unmeasured(&dev, first) {
            eprintln!("{label}: not measured ({first:?}): {why}");
        } else {
            assert_eq!(
                seen,
                untold(dev.raw.properties().description.driver_id, first, 0xc3),
                "{label}"
            );
        }
    }
}
