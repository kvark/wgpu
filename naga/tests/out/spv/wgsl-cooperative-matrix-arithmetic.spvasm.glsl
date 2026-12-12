#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer _6_5
{
    float _m0[];
} _5;

void main()
{
    coopmat<float, gl_ScopeSubgroup, 8u, 8u, gl_MatrixUseAccumulator> _25;
    coopMatLoad(_25, _5._m0, 0u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
    coopmat<float, gl_ScopeSubgroup, 8u, 8u, gl_MatrixUseAccumulator> _28;
    coopMatLoad(_28, _5._m0, 64u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
    coopMatStore(_25 + _28, _5._m0, 128u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
    coopMatStore(_25 - _28, _5._m0, 192u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
    coopMatStore(_25 * 2.0, _5._m0, 256u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
    coopMatStore(_28 * 0.5, _5._m0, 320u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
}

