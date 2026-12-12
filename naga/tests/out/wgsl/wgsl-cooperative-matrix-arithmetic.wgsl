enable wgpu_cooperative_matrix;

@group(0) @binding(0)
var<storage, read_write> ext: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main() {
    let a = coopLoad<coop_mat8x8<f32,C>>((&ext[0]), 8u);
    let b = coopLoad<coop_mat8x8<f32,C>>((&ext[64]), 8u);
    coopStore((a + b), (&ext[128]), 8u);
    coopStore((a - b), (&ext[192]), 8u);
    coopStore((a * 2f), (&ext[256]), 8u);
    coopStore((0.5f * b), (&ext[320]), 8u);
    return;
}
