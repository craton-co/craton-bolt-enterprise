// SPDX-License-Identifier: BUSL-1.1

use bolt_core_spi::{DeviceContext, DeviceId, GpuVec, StreamPriority};
use bolt_shuffle_ucx::PendingRdmaBorrow;

fn main() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let mut vec = GpuVec::<f64>::from_slice(&ctx, &[1.0, 2.0, 3.0]).unwrap();
    let event = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(vec.view(), event);
    let _mut_view = vec.view_mut();
    let _ = pending.is_complete();
}
