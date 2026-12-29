# Allows a anisotropic elastic material.

struct StVenant{CT <: SymmetricTensor{4}} <: AbstractMaterial
    C::CT
end
function MMB.material_response(m::StVenant, F::Tensor{2,3}, old, args...)
    ∂P∂F, P, _ = hessian(defgrad -> free_energy(m, defgrad), F, :all)
    return P, ∂P∂F, old
end
function free_energy(m::StVenant, F::Tensor{2,3})
    C = tdot(F)
    E = (C - one(C)) / 2
    return (E ⊡ m.C ⊡ E) / 2
end

MMB.get_tensorbase(::StVenant) = Tensor{2,3}
MMB.get_vector_eltype(::StVenant{CT}) where {CT} = eltype(CT)
