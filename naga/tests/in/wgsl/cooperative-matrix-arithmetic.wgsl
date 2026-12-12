enable wgpu_cooperative_matrix;

@group(0) @binding(0)
var<storage, read_write> ext: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main() {
    let a = coopLoad<coop_mat8x8<f32, C>>(&ext[0]);
    let b = coopLoad<coop_mat8x8<f32, C>>(&ext[64]);
    coopStore(a + b, &ext[128]);
    coopStore(a - b, &ext[192]);
    coopStore(a * 2.0, &ext[256]);
    coopStore(0.5 * b, &ext[320]);
}
