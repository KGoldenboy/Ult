//! Zero-Crate Pure Rust FFI Bindings to AOT-Compiled `ult_kernels` shared library.
//!
//! Dynamically loads `ult_kernels.dll` on Windows (`LoadLibraryA` / `GetProcAddress` /
//! `FreeLibrary`) and `libult_kernels.so` on Unix (`dlopen` / `dlsym` / `dlclose` via raw
//! libc FFI), requiring zero external crates and zero link-time CUDA SDK libraries.
//!
//! ABI matches `include/ult/ult_c_api.h`, `include/ult/core/ult_status.h`, and
//! `include/ult/core/ult_types.h` byte-for-byte.

#![allow(dead_code)]

use std::env;
use std::ffi::{c_void, CStr, CString};
use std::fmt;
use std::path::{Path, PathBuf};

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const i8) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const i8) -> *mut c_void;
    fn FreeLibrary(hLibModule: *mut c_void) -> i32;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const i8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

#[cfg(unix)]
const RTLD_NOW: i32 = 2;

#[cfg(windows)]
const AOT_LIB_NAME: &str = "ult_kernels.dll";
#[cfg(unix)]
const AOT_LIB_NAME: &str = "libult_kernels.so";
#[cfg(not(any(windows, unix)))]
const AOT_LIB_NAME: &str = "ult_kernels.dll";

unsafe fn open_library(path: *const i8) -> *mut c_void {
    #[cfg(windows)]
    {
        LoadLibraryA(path)
    }
    #[cfg(unix)]
    {
        dlopen(path, RTLD_NOW)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        std::ptr::null_mut()
    }
}

unsafe fn get_symbol(handle: *mut c_void, name: *const i8) -> *mut c_void {
    #[cfg(windows)]
    {
        GetProcAddress(handle, name)
    }
    #[cfg(unix)]
    {
        dlsym(handle, name)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (handle, name);
        std::ptr::null_mut()
    }
}

unsafe fn close_library(handle: *mut c_void) {
    #[cfg(windows)]
    {
        let _ = FreeLibrary(handle);
    }
    #[cfg(unix)]
    {
        dlclose(handle);
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = handle;
    }
}

/// Raw status codes matching `enum ult_status_t` in `include/ult/core/ult_status.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UltStatus {
    Ok = 0,
    InvalidArg = 1,
    Cuda = 2,
    Oom = 3,
    Unsupported = 4,
    NotImplemented = 5,
    Unknown = -1,
}

impl UltStatus {
    #[inline]
    pub fn from_raw(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::InvalidArg,
            2 => Self::Cuda,
            3 => Self::Oom,
            4 => Self::Unsupported,
            5 => Self::NotImplemented,
            _ => Self::Unknown,
        }
    }

    #[inline]
    pub fn is_ok(self) -> bool {
        matches!(self, Self::Ok)
    }
}

impl fmt::Display for UltStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Ok => "ULT_OK",
            Self::InvalidArg => "ULT_ERR_INVALID_ARG",
            Self::Cuda => "ULT_ERR_CUDA",
            Self::Oom => "ULT_ERR_OOM",
            Self::Unsupported => "ULT_ERR_UNSUPPORTED",
            Self::NotImplemented => "ULT_ERR_NOT_IMPLEMENTED",
            Self::Unknown => "ULT_ERR_UNKNOWN",
        };
        f.write_str(s)
    }
}

/// Error returned by `UltAotLib` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UltError {
    pub status: UltStatus,
    pub raw_code: i32,
    pub message: String,
}

impl fmt::Display for UltError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (code={}): {}", self.status, self.raw_code, self.message)
    }
}

impl std::error::Error for UltError {}

/// Exact C ABI layout of `struct ult_device_info_t` from `include/ult/core/ult_types.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UltDeviceInfoRaw {
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub total_global_mem: usize,
    pub shared_mem_per_block: usize,
    pub name: [u8; 256],
}

impl Default for UltDeviceInfoRaw {
    fn default() -> Self {
        Self {
            device_id: 0,
            sm_major: 0,
            sm_minor: 0,
            multiprocessor_count: 0,
            warp_size: 0,
            total_global_mem: 0,
            shared_mem_per_block: 0,
            name: [0u8; 256],
        }
    }
}

/// Safe idiomatic Rust representation of `ult_device_info_t`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UltDeviceInfo {
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub total_global_mem: usize,
    pub shared_mem_per_block: usize,
    pub name: String,
}

impl UltDeviceInfo {
    /// Returns the SM architecture string (e.g. `"sm_86"`).
    pub fn sm_arch(&self) -> String {
        format!("sm_{}{}", self.sm_major, self.sm_minor)
    }
}

type FnUltVersion = unsafe extern "C" fn() -> *const i8;
type FnUltStatusStr = unsafe extern "C" fn(i32) -> *const i8;
type FnUltDeviceInfo = unsafe extern "C" fn(i32, *mut UltDeviceInfoRaw) -> i32;
type FnUltRmsnormBf16 = unsafe extern "C" fn(
    *const u16,
    *const u16,
    *mut u16,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnUltGemvW2Swiglu = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut u16,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnUltW4a16Swiglu = unsafe extern "C" fn(
    *const u32,
    *const u16,
    *const u16,
    *const u32,
    *const u16,
    *const u16,
    *const u16,
    *mut u16,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnUltPrefillTc = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut u16,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;

/// Dynamic handle to the AOT-compiled `ult_kernels` shared library.
pub struct UltAotLib {
    dll: *mut c_void,
    loaded_path: PathBuf,
    fn_version: FnUltVersion,
    fn_status_str: Option<FnUltStatusStr>,
    fn_device_info: FnUltDeviceInfo,
    fn_rmsnorm_bf16: FnUltRmsnormBf16,
    fn_gemv_w2_swiglu: Option<FnUltGemvW2Swiglu>,
    fn_w4a16_swiglu: Option<FnUltW4a16Swiglu>,
    fn_prefill_tc_q4_1: Option<FnUltPrefillTc>,
    fn_prefill_tc_w2_g128: Option<FnUltPrefillTc>,
}

// SAFETY: The DLL handle and resolved function pointers are immutable after
// construction and all exported C functions are thread-safe CUDA entry points.
unsafe impl Send for UltAotLib {}
unsafe impl Sync for UltAotLib {}

impl Drop for UltAotLib {
    fn drop(&mut self) {
        if !self.dll.is_null() {
            unsafe {
                close_library(self.dll);
            }
            self.dll = std::ptr::null_mut();
        }
    }
}

unsafe fn load_symbol<T>(dll: *mut c_void, name: &str) -> Result<T, String> {
    let c_name = CString::new(name)
        .map_err(|_| format!("Invalid symbol name containing NUL: {}", name))?;
    let ptr = get_symbol(dll, c_name.as_ptr());
    if ptr.is_null() {
        return Err(format!("Missing required symbol `{}` in {}", name, AOT_LIB_NAME));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn try_load_symbol<T>(dll: *mut c_void, name: &str) -> Option<T> {
    let c_name = CString::new(name).ok()?;
    let ptr = get_symbol(dll, c_name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

impl UltAotLib {
    /// Dynamically load the AOT `ult_kernels` library using the standard search order:
    /// 1. `ULT_LIB_PATH` environment variable (if set and non-empty)
    /// 2. `../build/bin/<lib>` and `../build/lib/<lib>`
    /// 3. `./<lib>`
    /// 4. `<CARGO_MANIFEST_DIR>/../build/{bin,lib}/<lib>` (fallback for tests)
    pub fn load() -> Result<Self, String> {
        let lib_name = AOT_LIB_NAME;
        let mut candidates: Vec<PathBuf> = Vec::with_capacity(6);
        if let Ok(env_path) = env::var("ULT_LIB_PATH") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        candidates.push(PathBuf::from("../build/bin").join(lib_name));
        candidates.push(PathBuf::from("../build/lib").join(lib_name));
        candidates.push(PathBuf::from("./").join(lib_name));
        let manifest_build = Path::new(env!("CARGO_MANIFEST_DIR")).join("../build");
        candidates.push(manifest_build.join("bin").join(lib_name));
        candidates.push(manifest_build.join("lib").join(lib_name));

        let mut tried = Vec::with_capacity(candidates.len());
        for cand in candidates {
            tried.push(cand.display().to_string());
            if let Ok(lib) = Self::load_from_path(&cand) {
                return Ok(lib);
            }
        }

        Err(format!(
            "Failed to load {}; searched: [{}]",
            lib_name,
            tried.join(", ")
        ))
    }

    /// Dynamically load the AOT `ult_kernels` library from an explicit filesystem path.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let resolved = if path.is_relative() {
            env::current_dir()
                .map_err(|e| format!("Failed to resolve library path `{}`: {}", path.display(), e))?
                .join(path)
        } else {
            path.to_path_buf()
        };
        let path_str = resolved
            .to_str()
            .ok_or_else(|| format!("Non-UTF-8 library path: {}", resolved.display()))?;
        let c_path = CString::new(path_str)
            .map_err(|_| format!("Library path contains NUL byte: {}", resolved.display()))?;

        let dll = unsafe { open_library(c_path.as_ptr()) };
        if dll.is_null() {
            return Err(format!("Failed to load library `{}`", resolved.display()));
        }

        let res = unsafe {
            let fn_version: FnUltVersion = load_symbol(dll, "ult_version")?;
            let fn_status_str: Option<FnUltStatusStr> = try_load_symbol(dll, "ult_status_str");
            let fn_device_info: FnUltDeviceInfo = load_symbol(dll, "ult_device_info")?;
            let fn_rmsnorm_bf16: FnUltRmsnormBf16 = load_symbol(dll, "ult_rmsnorm_bf16")?;
            let fn_gemv_w2_swiglu: Option<FnUltGemvW2Swiglu> =
                try_load_symbol(dll, "ult_quant_gemv_w2_g128_swiglu");
            let fn_w4a16_swiglu: Option<FnUltW4a16Swiglu> =
                try_load_symbol(dll, "ult_w4a16_lop3_gate_up_swiglu_bf16");
            let fn_prefill_tc_q4_1: Option<FnUltPrefillTc> =
                try_load_symbol(dll, "ult_moe_prefill_tc_q4_1");
            let fn_prefill_tc_w2_g128: Option<FnUltPrefillTc> =
                try_load_symbol(dll, "ult_moe_prefill_tc_w2_g128");
            Ok(Self {
                dll,
                loaded_path: path.to_path_buf(),
                fn_version,
                fn_status_str,
                fn_device_info,
                fn_rmsnorm_bf16,
                fn_gemv_w2_swiglu,
                fn_w4a16_swiglu,
                fn_prefill_tc_q4_1,
                fn_prefill_tc_w2_g128,
            })
        };

        if res.is_err() {
            unsafe {
                close_library(dll);
            }
        }
        res
    }

    /// Path from which the `ult_kernels` library was loaded.
    pub fn loaded_path(&self) -> &Path {
        &self.loaded_path
    }

    /// Safe wrapper around `ult_version()`.
    pub fn version(&self) -> &str {
        let ptr = unsafe { (self.fn_version)() };
        if ptr.is_null() {
            return "";
        }
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
    }

    /// Safe wrapper around `ult_status_str(status)`.
    pub fn status_str(&self, raw_code: i32) -> String {
        if let Some(f) = self.fn_status_str {
            let ptr = unsafe { f(raw_code) };
            if !ptr.is_null() {
                if let Ok(s) = unsafe { CStr::from_ptr(ptr) }.to_str() {
                    return s.to_string();
                }
            }
        }
        UltStatus::from_raw(raw_code).to_string()
    }

    fn check_status(&self, raw_code: i32, op: &str) -> Result<(), UltError> {
        let status = UltStatus::from_raw(raw_code);
        if status.is_ok() {
            Ok(())
        } else {
            Err(UltError {
                status,
                raw_code,
                message: format!("{} failed: {}", op, self.status_str(raw_code)),
            })
        }
    }

    /// Safe wrapper around `ult_device_info(device_id, &mut out_info)`.
    pub fn device_info(&self, device_id: i32) -> Result<UltDeviceInfo, UltError> {
        let mut raw = UltDeviceInfoRaw::default();
        let code = unsafe { (self.fn_device_info)(device_id, &mut raw as *mut UltDeviceInfoRaw) };
        self.check_status(code, "ult_device_info")?;

        let nul_pos = raw
            .name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw.name.len());
        let name = String::from_utf8_lossy(&raw.name[..nul_pos]).into_owned();

        Ok(UltDeviceInfo {
            device_id: raw.device_id,
            sm_major: raw.sm_major,
            sm_minor: raw.sm_minor,
            multiprocessor_count: raw.multiprocessor_count,
            warp_size: raw.warp_size,
            total_global_mem: raw.total_global_mem,
            shared_mem_per_block: raw.shared_mem_per_block,
            name,
        })
    }

    /// Wrapper around `ult_rmsnorm_bf16(x, weight, out, rows, hidden_dim, eps, stream)`.
    ///
    /// # Safety
    /// `x_dev`, `weight_dev`, and `out_dev` must be valid CUDA device pointers to
    /// BF16 buffers of at least `rows * hidden_dim`, `hidden_dim`, and
    /// `rows * hidden_dim` elements respectively (or null to test `InvalidArg` handling).
    /// `stream` must be null (default stream) or a valid `cudaStream_t` / `CUstream`.
    pub unsafe fn rmsnorm_bf16(
        &self,
        x_dev: u64,
        weight_dev: u64,
        out_dev: u64,
        rows: i32,
        hidden_dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), UltError> {
        let code = (self.fn_rmsnorm_bf16)(
            x_dev as *const u16,
            weight_dev as *const u16,
            out_dev as *mut u16,
            rows,
            hidden_dim,
            eps,
            stream,
        );
        self.check_status(code, "ult_rmsnorm_bf16")
    }

    /// Returns true if all Phase 2 fused & TC prefill symbols resolved in the library.
    pub fn has_phase2_fused_symbols(&self) -> bool {
        self.fn_gemv_w2_swiglu.is_some()
            && self.fn_w4a16_swiglu.is_some()
            && self.fn_prefill_tc_q4_1.is_some()
            && self.fn_prefill_tc_w2_g128.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_aot_lib_present() -> bool {
        let lib_name = AOT_LIB_NAME;
        let manifest_build = Path::new(env!("CARGO_MANIFEST_DIR")).join("../build");
        [
            PathBuf::from("../build/bin").join(lib_name),
            PathBuf::from("../build/lib").join(lib_name),
            PathBuf::from("./").join(lib_name),
            manifest_build.join("bin").join(lib_name),
            manifest_build.join("lib").join(lib_name),
        ]
        .iter()
        .any(|p| p.exists())
    }

    fn load_runtime_test_lib() -> Option<UltAotLib> {
        let strict = env::var_os("ULT_LIB_PATH").is_some()
            || env::var("ULT_RUN_RUNTIME_TESTS").as_deref() == Ok("1");
        let loaded = match env::var("ULT_LIB_PATH") {
            Ok(p) if !p.trim().is_empty() => UltAotLib::load_from_path(Path::new(p.trim())),
            _ => UltAotLib::load(),
        };
        match loaded {
            Ok(lib) => Some(lib),
            Err(e) => {
                if strict || default_aot_lib_present() {
                    panic!("failed to load ult_kernels for runtime test: {}", e);
                }
                eprintln!("skipping runtime test (ult_kernels library not built): {}", e);
                None
            }
        }
    }

    #[test]
    fn test_device_info_abi_layout() {
        // 5 * i32 (20B) + 4B pad + 2 * usize (16B) + [u8; 256] = 296 bytes on 64-bit targets.
        assert_eq!(std::mem::size_of::<UltDeviceInfoRaw>(), 296);
        assert_eq!(std::mem::align_of::<UltDeviceInfoRaw>(), std::mem::align_of::<usize>());
    }

    #[test]
    fn test_ult_aot_load_version_and_device_info() {
        let lib = match load_runtime_test_lib() {
            Some(lib) => lib,
            None => return,
        };

        let ver = lib.version();
        assert!(
            !ver.is_empty(),
            "ult_version() returned empty string from {}",
            lib.loaded_path().display()
        );

        let info = lib
            .device_info(0)
            .expect("ult_device_info(0) should succeed");
        assert_eq!(info.device_id, 0);
        assert!(!info.name.is_empty());
        assert!(info.sm_major >= 6, "expected Pascal+ GPU, got {}", info.sm_arch());
        assert!(info.sm_minor >= 0 && info.sm_minor <= 9);
        assert_eq!(info.sm_arch(), format!("sm_{}{}", info.sm_major, info.sm_minor));
        assert!(info.multiprocessor_count > 0);
        assert_eq!(info.warp_size, 32);
        assert!(info.total_global_mem > 1024 * 1024 * 1024);
    }

    #[test]
    fn test_ult_aot_rmsnorm_bf16_invalid_args() {
        let lib = match load_runtime_test_lib() {
            Some(lib) => lib,
            None => return,
        };
        let err = unsafe {
            lib.rmsnorm_bf16(0, 0, 0, 1, 2048, 1e-6, std::ptr::null_mut())
        }
        .expect_err("null pointers must return InvalidArg");
        assert_eq!(err.status, UltStatus::InvalidArg);
    }

    #[test]
    fn test_ult_aot_phase2_symbols_resolved() {
        let lib = match load_runtime_test_lib() {
            Some(lib) => lib,
            None => return,
        };
        assert!(
            lib.has_phase2_fused_symbols(),
            "Expected Phase 2 fused & INT8 TC prefill symbols to resolve in {}",
            lib.loaded_path().display()
        );
    }
}
