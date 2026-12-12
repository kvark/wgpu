enable wgpu_cooperative_matrix;

@group(0) @binding(0) var<storage> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(32)
fn main() {
    let a = coopLoad<coop_mat8x8<f32, C>>(&src[0], 8u);
    let b = coopLoad<coop_mat8x8<f32, C>>(&src[64], 8u);
    coopStore(a + b, &dst[0], 8u);
    coopStore(a - b, &dst[64], 8u);
    coopStore(a * 2.0, &dst[128], 8u);
    coopStore(0.5 * b, &dst[192], 8u);
}
