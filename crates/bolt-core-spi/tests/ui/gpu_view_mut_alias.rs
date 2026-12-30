// SPDX-License-Identifier: Apache-2.0
use bolt_core_spi::{DeviceContext, DeviceId, GpuVec};

fn main() {
    let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_89");
    let mut vec = GpuVec::<u32>::zeros(&ctx, 16).unwrap();
    let w = vec.view_mut();
    let r = vec.view();
    let _ = (w.len(), r.len());
}
