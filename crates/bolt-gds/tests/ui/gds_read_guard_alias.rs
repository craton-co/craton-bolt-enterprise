// SPDX-License-Identifier: BUSL-1.1

use bolt_core_spi::{DeviceContext, DeviceId, GpuVec, StreamPriority};
use bolt_gds::{gds_read_async, CuFileDriver, GdsFile};

fn main() {
    let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_89");
    let stream = ctx.create_stream(StreamPriority::Normal);
    let driver = CuFileDriver::open();
    let gds = GdsFile::open("Cargo.toml", driver).unwrap();
    let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();
    let guard = gds_read_async(&gds, 0, dst.view_mut(), &stream).unwrap();
    let _snap = dst.copy_to_vec();
    let _ = guard.wait();
}
