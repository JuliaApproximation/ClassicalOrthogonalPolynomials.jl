module ClassicalOrthogonalPolynomials
using LazyBandedMatrices: LazyBandedLayout
using InfiniteArrays: parentindices
using IntervalSets: UnitRange
using ContinuumArrays, QuasiArrays, LazyArrays, FillArrays, BandedMatrices, BlockArrays,
    IntervalSets, DomainSets, ArrayLayouts, SpecialFunctions,
    InfiniteLinearAlgebra, InfiniteArrays, LinearAlgebra, FastGaussQuadrature, FastTransforms, FFTW,
    LazyBandedMatrices, HypergeometricFunctions, RecurrenceRelationships

import Base: @_inline_meta, axes, getindex, unsafe_getindex, convert, prod, *, /, \, +, -,
                IndexStyle, IndexLinear, ==, OneTo, tail, similar, copyto!, copy, setindex,
                first, last, Slice, size, length, axes, IdentityUnitRange, sum, _sum, cumsum,
                to_indices, tail, getproperty, inv, show, isapprox, summary,
                findall, searchsortedfirst, diff, minimum, maximum, extrema, all, isreal
import Base.Broadcast: materialize, BroadcastStyle, broadcasted, Broadcasted
import LazyArrays: MemoryLayout, Applied, ApplyStyle, flatten, _flatten, adjointlayout,
                sub_materialize, arguments, sub_paddeddata, paddeddata, AbstractPaddedLayout, PaddedColumns, resizedata!, LazyVector, ApplyLayout, call,
                _mul_arguments, CachedVector, CachedMatrix, LazyVector, LazyMatrix, axpy!, AbstractLazyLayout, BroadcastLayout,
                AbstractCachedVector, AbstractCachedMatrix, paddeddata, cache_filldata!,
                simplifiable, PaddedArray, converteltype, simplify
import ArrayLayouts: LayoutMatrix, MatMulVecAdd, materialize!, sublayout, sub_materialize, lmul!, ldiv!, ldiv, transposelayout, triangulardata,
                        subdiagonaldata, diagonaldata, supdiagonaldata, mul, rowsupport, colsupport
import LazyBandedMatrices: SymTridiagonal, Bidiagonal, Tridiagonal, unitblocks, BlockRange1, AbstractLazyBandedLayout
import LinearAlgebra: pinv, factorize, qr, adjoint, transpose, dot, mul!, reflectorApply!
import BandedMatrices: AbstractBandedLayout, AbstractBandedMatrix, _BandedMatrix, bandeddata
import FillArrays: AbstractFill, getindex_value, SquareEye
import DomainSets: components
import QuasiArrays: cardinality, checkindex, QuasiAdjoint, QuasiTranspose, Inclusion, SubQuasiArray,
                    QuasiDiagonal, MulQuasiArray, MulQuasiMatrix, MulQuasiVector, QuasiMatMulMat,
                    ApplyQuasiArray, ApplyQuasiMatrix, LazyQuasiArrayApplyStyle, AbstractQuasiArrayApplyStyle,
                    LazyQuasiArray, LazyQuasiVector, LazyQuasiMatrix, LazyLayout, LazyQuasiArrayStyle,
                    _getindex, layout_getindex, AbstractQuasiArray, AbstractQuasiMatrix, AbstractQuasiVector,
                    AbstractQuasiFill, equals_layout, QuasiArrayLayout, PolynomialLayout, diff_layout, findall_layout, minimum_layout, maximum_layout, extrema_layout

import InfiniteArrays: OneToInf, InfAxes, Infinity, AbstractInfUnitRange, InfiniteCardinal, InfRanges
import InfiniteLinearAlgebra: chop!, chop, pad, choplength, compatible_resize!, partialcholesky!, SymTridiagonalConjugation, TridiagonalConjugation
import ContinuumArrays: Basis, Weight, basis_axes, @simplify, AbstractAffineQuasiVector, ProjectionFactorization,
    grid, plotgrid, plotgrid_layout, plotvalues_layout, grid_layout, transform_ldiv, TransformFactorization, MappedFactorization, WeightedFactorization, QInfAxes, broadcastbasis, ExpansionLayout, basismap,
    AffineQuasiVector, AffineMap, AbstractWeightLayout, AbstractWeightedBasisLayout, WeightedBasisLayout, WeightedBasisLayouts, demap, AbstractBasisLayout, BasisLayout,
    checkpoints, weight, unweighted, MappedBasisLayouts, sum_layout, invmap, plan_ldiv, layout_broadcasted, MappedBasisLayout, MappedWeightLayout, SubBasisLayout, broadcastbasis_layout,
    plan_grid_transform, plan_transform, plan_itransform, plan_itransform_layout, MAX_PLOT_POINTS, MulPlan, ApplyPlan, grammatrix, AdjointBasisLayout, grammatrix_layout, plan_transform_layout, _cumsum, uplus_components_basis, uplus_basis_size, coefficient_vcat,
    laplacian, abslaplacian
import FastTransforms: Λ, ChebyshevGrid, chebyshevpoints, Plan, ScaledPlan, th_cheb2leg, th_leg2cheb, th_ultra2ultra, th_jac2jac, th_jac2cheb, th_cheb2jac, pochhammer
import RecurrenceRelationships: forwardrecurrence, forwardrecurrence!, clenshaw, clenshaw!,
                        check_clenshaw_recurrences, polynomialtype
import RecurrenceRelationshipArrays: initiateforwardrecurrence, Clenshaw
import FastGaussQuadrature: jacobimoment

import BlockArrays: blockedrange, _BlockedUnitRange, unblock, _BlockArray, block, blockindex, BlockSlice, blockvec
import BandedMatrices: bandwidths

export OrthogonalPolynomial, Normalized, LanczosPolynomial,
            Hermite, Jacobi, Legendre, Chebyshev, ChebyshevT, ChebyshevU, ChebyshevInterval, Ultraspherical, Fourier, Laurent, Laguerre,
            HermiteWeight, JacobiWeight, ChebyshevWeight, ChebyshevGrid, ChebyshevTWeight, ChebyshevUWeight, UltrasphericalWeight, LegendreWeight, LaguerreWeight,
            WeightedUltraspherical, WeightedChebyshev, WeightedChebyshevT, WeightedChebyshevU, WeightedJacobi,
            ∞, Derivative, .., Inclusion,
            chebyshevt, chebyshevu, legendre, jacobi, ultraspherical,
            legendrep, jacobip, ultrasphericalc, laguerrel,hermiteh, normalizedjacobip,
            jacobimatrix, jacobiweight, legendreweight, chebyshevtweight, chebyshevuweight, Weighted, PiecewiseInterlace, plan_transform,
            expand, transform


import Base: oneto


include("interlace.jl")
include("standardchop.jl")

const WeightedBasis{T, A<:AbstractQuasiVector, B<:Basis} = BroadcastQuasiMatrix{T,typeof(*),<:Tuple{A,B}}
abstract type OrthogonalPolynomial{T} <: Basis{T} end
abstract type AbstractOPLayout <: AbstractBasisLayout end
struct OPLayout <: AbstractOPLayout end
MemoryLayout(::Type{<:OrthogonalPolynomial}) = OPLayout()

include("adaptivetransform.jl")

Base.isassigned(P::OrthogonalPolynomial, x, n) = (x ∈ axes(P,1)) && (n ∈ axes(P,2))

sublayout(::AbstractOPLayout, ::Type{<:Tuple{<:AbstractAffineQuasiVector,<:Slice}}) = MappedOPLayout()

"""
    MappedOPLayout

represents an OP that is (usually affine) mapped OP
"""
struct MappedOPLayout <: AbstractOPLayout end

"""
    WeightedOPLayout

represents an OP multiplied by its orthogonality weight.
"""
struct WeightedOPLayout{Lay<:AbstractOPLayout} <: AbstractWeightedBasisLayout end

grid_layout(::WeightedOPLayout, P, n) = grid(unweighted(P), n)

isorthogonalityweighted(::WeightedOPLayout, _) = true
function isorthogonalityweighted(::AbstractWeightedBasisLayout, wS)
    w,S = arguments(wS)
    w == orthogonalityweight(S)
end

isorthogonalityweighted(wS) = isorthogonalityweighted(MemoryLayout(wS), wS)


equals_layout(::MappedOPLayout, ::MappedOPLayout, P, Q) = demap(P) == demap(Q) && basismap(P) == basismap(Q)
equals_layout(::MappedOPLayout, ::MappedBasisLayouts, P, Q) = demap(P) == demap(Q) && basismap(P) == basismap(Q)
equals_layout(::MappedBasisLayouts, ::MappedOPLayout, P, Q) = demap(P) == demap(Q) && basismap(P) == basismap(Q)

broadcastbasis_layout(::typeof(+), ::MappedOPLayout, layB, P, Q) = broadcastbasis_layout(+, MappedBasisLayout(), layB, P, Q)
broadcastbasis_layout(::typeof(+), layA, ::MappedOPLayout, P, Q) = broadcastbasis_layout(+, layA, MappedBasisLayout(), P, Q)
broadcastbasis_layout(::typeof(+), ::MappedOPLayout, ::MappedOPLayout, P, Q) = broadcastbasis_layout(+, MappedBasisLayout(), MappedBasisLayout(), P, Q)
broadcastbasis_layout(::typeof(+), ::MappedOPLayout, M::MappedBasisLayout, P, Q) = broadcastbasis_layout(+, MappedBasisLayout(), M, P, Q)
broadcastbasis_layout(::typeof(+), L::MappedBasisLayout, ::MappedOPLayout, P, Q) = broadcastbasis_layout(+, L, MappedBasisLayout(), P, Q)
sum_layout(::MappedOPLayout, A, dims) = sum_layout(MappedBasisLayout(), A, dims)

equals_layout(::AbstractOPLayout, ::AbstractWeightedBasisLayout, _, _) = false # Weighted-Legendre doesn't exist
equals_layout(::AbstractWeightedBasisLayout, ::AbstractOPLayout, _, _) = false # Weighted-Legendre doesn't exist

equals_layout(::WeightedOPLayout, ::WeightedOPLayout, wP, wQ) = unweighted(wP) == unweighted(wQ)
equals_layout(::WeightedOPLayout, ::WeightedBasisLayout, wP, wQ) = unweighted(wP) == unweighted(wQ) && weight(wP) == weight(wQ)
equals_layout(::WeightedBasisLayout, ::WeightedOPLayout, wP, wQ) = unweighted(wP) == unweighted(wQ) && weight(wP) == weight(wQ)
equals_layout(::WeightedBasisLayout{<:AbstractOPLayout}, ::WeightedBasisLayout{<:AbstractOPLayout}, wP, wQ) = unweighted(wP) == unweighted(wQ) && weight(wP) == weight(wQ)


copy(L::Ldiv{MappedOPLayout,Lay}) where Lay = copy(Ldiv{MappedBasisLayout,Lay}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,Lay}) where Lay<:ExpansionLayout = copy(Ldiv{MappedBasisLayout,Lay}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,Lay}) where Lay<:AbstractLazyLayout = copy(Ldiv{MappedBasisLayout,Lay}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,Lay}) where Lay<:AbstractBasisLayout = copy(Ldiv{MappedBasisLayout,Lay}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,BroadcastLayout{typeof(-)}}) = copy(Ldiv{MappedBasisLayout,BroadcastLayout{typeof(-)}}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,BroadcastLayout{typeof(+)}}) = copy(Ldiv{MappedBasisLayout,BroadcastLayout{typeof(+)}}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,BroadcastLayout{typeof(*)}}) = copy(Ldiv{MappedBasisLayout,BroadcastLayout{typeof(*)}}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,ApplyLayout{typeof(hcat)}}) = copy(Ldiv{MappedBasisLayout,ApplyLayout{typeof(hcat)}}(L.A,L.B))
copy(L::Ldiv{MappedOPLayout,ApplyLayout{typeof(*)}}) = copy(Ldiv{MappedBasisLayout,ApplyLayout{typeof(*)}}(L.A,L.B))

for op in (:real, :imag)
    @eval layout_broadcasted(::Tuple{MappedOPLayout}, ::typeof($op), P) = layout_broadcasted((MappedBasisLayout(),), $op, P)
end


# OPs are immutable
copy(a::OrthogonalPolynomial) = a

"""
    jacobimatrix(P)

returns the Jacobi matrix `X` associated to a quasi-matrix of orthogonal polynomials
satisfying
```julia
x = axes(P,1)
x*P == P*X
```
Note that `X` is the transpose of the usual definition of the Jacobi matrix.
"""
jacobimatrix(P, n...) = jacobimatrix_layout(MemoryLayout(P), P, n...)

jacobimatrix_layout(lay, P) = error("Override for $(typeof(P))")


"""
    _tritrunc(X,n)

does a square truncation of a tridiagonal matrix.
"""
function _tritrunc(_, X, n)
    c,a,b = subdiagonaldata(X),diagonaldata(X),supdiagonaldata(X)
    Tridiagonal(c[OneTo(n-1)],a[OneTo(n)],b[OneTo(n-1)])
end

function _tritrunc(::SymTridiagonalLayout, X, n)
    a,b = diagonaldata(X),supdiagonaldata(X)
    SymTridiagonal(a[OneTo(n)],b[OneTo(n-1)])
end

_tritrunc(X, n) = _tritrunc(MemoryLayout(X), X, n)

jacobimatrix_layout(lay, P, n) = _tritrunc(jacobimatrix(P), n)


function recurrencecoefficients_layout(lay, Q)
    T = eltype(Q)
    X = jacobimatrix(Q)
    c,a,b = subdiagonaldata(X), diagonaldata(X), supdiagonaldata(X)
    inv.(c), -(a ./ c), Vcat(zero(T), b) ./ c
end

"""
    recurrencecoefficients(P)

returns a `(A,B,C)` associated with the Orthogonal Polynomials P,
satisfying for `x in axes(P,1)`
```julia
P[x,2] == (A[1]*x + B[1])*P[x,1]
P[x,n+1] == (A[n]*x + B[n])*P[x,n] - C[n]*P[x,n-1]
```
Note that `C[1]`` is unused.

The relationship with the Jacobi matrix is:
```julia
1/A[n] == X[n+1,n]
-B[n]/A[n] == X[n,n]
C[n+1]/A[n+1] == X[n,n+1]
```
"""
recurrencecoefficients(Q) = recurrencecoefficients_layout(MemoryLayout(Q), Q)



singularities_layout(lay::BroadcastLayout, a) = singularitiesbroadcast(call(lay, a), map(singularities, arguments(lay, a))...)
singularities_layout(::WeightedBasisLayouts, a) = singularities_layout(BroadcastLayout{typeof(*)}(), a)
singularities_layout(::MappedWeightLayout, a) = view(singularities(demap(a)), basismap(a))
singularities_layout(::WeightedOPLayout, a) = singularities(weight(a))
singularities_layout(::ExpansionLayout, f) = singularities(basis(f))
singularities_layout(lay, a) = NoSingularities() # assume no singularities

"""
    singularities(f)

gives the singularity structure of an expansion, e.g.,
`JacobiWeight`.
"""
singularities(w) = singularities_layout(MemoryLayout(w), w)



struct NoSingularities end

## default is to just assume no singularities
singularitiesbroadcast(_...) = NoSingularities()

for op in (:+, :*)
    @eval singularitiesbroadcast(::typeof($op), A, B, C, D...) = singularitiesbroadcast(*, singularitiesbroadcast(*, A, B), C, D...)
    @eval singularitiesbroadcast(::typeof($op), ::NoSingularities, ::NoSingularities) = NoSingularities()
end

singularitiesbroadcast(::typeof(*), ::NoSingularities, b) = b
singularitiesbroadcast(::typeof(*), a, ::NoSingularities) = a


# for singularitiesbroadcast(literal_pow), ^, ...)
# singularitiesbroadcast(F::Function, G::Function, V::SubQuasiArray, K) = singularitiesbroadcast(F, G, parent(V), K)[parentindices(V)...]
# singularitiesbroadcast(F, V::SubQuasiArray...) = singularitiesbroadcast(F, map(parent,V)...)[parentindices(V...)...]
# singularitiesbroadcast(F, V::NoSingularities...) = NoSingularities() # default is to assume smooth




basis_axes(ax::Inclusion{<:Any,<:AbstractInterval}, v) = basis_axes_eltype(ax, ContinuumArrays._any_eltype(v), v)
basis_axes_eltype(ax, ::Type{T}, v) where T = convert(AbstractQuasiMatrix{T}, basis_singularities(ax, singularities(v)))
# vector-valued functions are expanded entrywise
function basis_axes_eltype(ax, ::Type{T}, v) where T<:AbstractArray
    z = zero(v[choice(ax)])
    SetindexInterlace(z, Fill(basis_axes_eltype(ax, eltype(T), v), length(z)))
end


singularities(::Number) = NoSingularities()
singularities(r::Base.RefValue) = r[] # pass through



orthogonalityweight(P::SubQuasiArray{<:Any,2,<:Any,<:Tuple{AbstractAffineQuasiVector,Slice}}) =
    orthogonalityweight(parent(P))[parentindices(P)[1]]


weighted(P::AbstractQuasiMatrix) = Weighted(P)

"""
gives the inner products of OPs with their weight, i.e., Weighted(P)'P.
"""
weightedgrammatrix(P) = weightedgrammatrix_layout(MemoryLayout(P), P)
function weightedgrammatrix_layout(::MappedOPLayout, P)
    Q = parent(P)
    kr,jr = parentindices(P)
    @assert kr isa AbstractAffineQuasiVector
    weightedgrammatrix(Q)/kr.A
end

grammatrix_layout(::MappedOPLayout, P) = grammatrix_layout(MappedBasisLayout(), P)
grammatrix_layout(::WeightedOPLayout{MappedOPLayout}, P) = grammatrix_layout(MappedBasisLayout(), P)
plan_grid_transform(::WeightedOPLayout{Lay}, P, szs::NTuple{N,Int}, dims=1:N) where {N,Lay} =
    plan_grid_transform(WeightedBasisLayout{Lay}(), P, szs, dims)
grid_layout(::WeightedOPLayout{Lay}, P, n...) where Lay = grid_layout(WeightedBasisLayout{Lay}(), P, n...)


OrthogonalPolynomial(w::Weight) =error("Override for $(typeof(w))")

@simplify *(B::QuasiDiagonal{<:Any,<:Inclusion}, C::OrthogonalPolynomial) = ApplyQuasiMatrix(*, C, jacobimatrix(C))

function layout_broadcasted(::Tuple{PolynomialLayout,AbstractOPLayout}, ::typeof(*), x::Inclusion, C)
    x == axes(C,1) || throw(DimensionMismatch())
    C*jacobimatrix(C)
end


# function broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), a::BroadcastQuasiVector, C::OrthogonalPolynomial)
#     axes(a,1) == axes(C,1) || throw(DimensionMismatch())
#     # re-expand in OP basis
#     broadcast(*, C * (C \ a), C)
# end

# function broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), a::AbstractAffineQuasiVector, C::OrthogonalPolynomial)
#     x = axes(C,1)
#     axes(a,1) == x || throw(DimensionMismatch())
#     broadcast(*, C * (C \ a), C)
# end



function jacobimatrix_layout(::MappedOPLayout, C, n...)
    T = eltype(C)
    P = parent(C)
    kr,jr = parentindices(C)
    @assert kr isa AbstractAffineQuasiVector
    Y = jacobimatrix(P, n...)
    kr.A \ (Y - kr.b * Eye{T}(size(Y,1)))
end

function recurrencecoefficients_layout(::MappedOPLayout, C, n...)
    P = parent(C)
    kr,jr = parentindices(C)
    @assert kr isa AbstractAffineQuasiVector
    A,B,C = recurrencecoefficients(P)
    A * kr.A, A*kr.b + B, C
end

include("clenshaw.jl")
include("ratios.jl")
include("normalized.jl")
include("monic.jl")
include("lanczos.jl")
include("choleskyQR.jl")

# Default is Golub–Welsch
grid_layout(::AbstractOPLayout, P, n::Integer) = eigvals(symtridiagonalize(jacobimatrix(P, n)))
grid_layout(::MappedOPLayout, P, n::Integer) = grid_layout(MappedBasisLayout(), P, n)
plotgrid_layout(::AbstractOPLayout, P, n::Integer) = grid(P, min(40n, MAX_PLOT_POINTS))
plotgrid_layout(::MappedOPLayout, P, n::Integer) = plotgrid_layout(MappedBasisLayout(), P, n)
plotvalues_layout(::ExpansionLayout{MappedOPLayout}, f, x...) = plotvalues_layout(ExpansionLayout{MappedBasisLayout}(), f, x...)

hasboundedendpoints(_) = false # assume blow up
function plotgrid_layout(::WeightedOPLayout, P, n::Integer)
    if hasboundedendpoints(weight(P))
        plotgrid(unweighted(P), n)
    else
        grid(unweighted(P), min(40n, MAX_PLOT_POINTS))
    end
end


function golubwelsch(X::AbstractMatrix)
    D, V = eigen(symtridiagonalize(X))  # Eigenvalue decomposition
    D, V[1,:].^2
end

function golubwelsch(P, n::Integer)
    x,w = golubwelsch(jacobimatrix(P, n))
    w .*= sum(orthogonalityweight(P))
    x,w
end

golubwelsch(V::SubQuasiArray) = golubwelsch(parent(V), maximum(parentindices(V)[2]))

function gaussradau(P::Monic{T}, n::Integer, endpt) where {T}
    ## See Thm 3.2 in Gautschi (2004)'s book 
    # n is number of interior points 
    J = jacobimatrix(P.P, n + 1)
    α, β = diagonaldata(J), supdiagonaldata(J)
    endpt = T(endpt)
    p0, p1 = P[endpt,n:n+1]
    a = endpt - β[end]^2 * p0 / p1
    α′ = vcat(@view(α[begin:end-1]), a)
    J′ = SymTridiagonal(α′, β)
    x, w = golubwelsch(J′) # not inferred
    w .*= sum(orthogonalityweight(P))
    if endpt ≤ axes(P, 1)[begin]
        x[1] = endpt # avoid rounding errors
    else
        x[end] = endpt
    end
    return x, w
end
gaussradau(P, n::Integer, endpt) = gaussradau(Monic(P), n, endpt)

function gausslobatto(P::Monic{T}, n::Integer) where {T}
    ## See Thm 3.6 of Gautschi (2004)'s book 
    # n is the number of interior points 
    a, b = axes(P, 1)[begin], axes(P, 1)[end]
    J = jacobimatrix(P.P, n + 2)
    α, β = diagonaldata(J), supdiagonaldata(J)
    p0a, p1a = P[a, (n+1):(n+2)]
    p0b, p1b = P[b, (n+1):(n+2)]
    # Solve Eq. 3.1.2.8 
    Δ = p1a * p0b - p1b * p0a # This could underflow/overflow for large n 
    aext = (a * p1a * p0b - b * p1b * p0a) / Δ
    bext = (b - a) * p1a * p1b / Δ
    α′ = vcat(@view(α[begin:end-1]), aext)
    β′ = vcat(@view(β[begin:end-1]), sqrt(bext)) # LazyBandedMatrices doesn't like when we use Vcat(array, scalar) apparently
    J′ = LazyBandedMatrices.SymTridiagonal(α′, β′)
    x, w = golubwelsch(J′)
    w .*= sum(orthogonalityweight(P))
    x[1] = a
    x[end] = b # avoid rounding errors. Doesn't affect the actual result but avoids e.g. domain errors
    return x, w
end
gausslobatto(P, n::Integer) = gausslobatto(Monic(P), n)

# Default is Golub–Welsch expansion
# note this computes the grid an extra time.
function plan_transform_layout(::AbstractOPLayout, P, szs::NTuple{N,Int}, dims=ntuple(identity,Val(N))) where N
    dimsz = getindex.(Ref(szs), dims) # get the sizes of transformed dimensions
    if P isa Normalized
        MulPlan(map(dimsz) do n
            (x,w) = golubwelsch(P, n)
            P[x,oneto(n)]'*Diagonal(w)
            end, dims)
    else
        Q = normalized(P)
        MulPlan(map(dimsz) do n
            (x,w) = golubwelsch(Q, n)
            D = (P \ Q)[1:n, 1:n]
            D*Q[x,oneto(n)]'*Diagonal(w)
            end, dims)
    end
end


plan_transform_layout(::MappedOPLayout, L, szs::NTuple{N,Int}, dims=ntuple(identity,Val(N))) where N = plan_transform_layout(MappedBasisLayout(), L, szs, dims)
plan_itransform_layout(::MappedOPLayout, L, szs::NTuple{N,Int}, dims=ntuple(identity,Val(N))) where N = plan_itransform_layout(MappedBasisLayout(), L, szs, dims)

@simplify function \(A::SubQuasiArray{<:Any,2,<:OrthogonalPolynomial}, B::SubQuasiArray{<:Any,2,<:OrthogonalPolynomial})
    axes(A,1) == axes(B,1) || throw(DimensionMismatch())
    _,jA = parentindices(A)
    _,jB = parentindices(B)
    (parent(A) \ parent(B))[jA, jB]
end

@simplify function \(A::SubQuasiArray{<:Any,2,<:OrthogonalPolynomial,<:Tuple{Any,Slice}}, B::SubQuasiArray{<:Any,2,<:OrthogonalPolynomial,<:Tuple{Any,Slice}})
    axes(A,1) == axes(B,1) || throw(DimensionMismatch())
    parent(A) \ parent(B)
end

# assume we can expand w_B in wA to reduce to polynomial multiplication
# function \(wA::WeightedOrthogonalPolynomial, wB::WeightedOrthogonalPolynomial)
#     _,A = arguments(wA)
#     w_B,B = arguments(wB)
#     A \ ((A * (wA \ w_B)) .* B)
# end

## special expansion routines for constants and x
function _op_ldiv(P::AbstractQuasiMatrix{V}, f::AbstractQuasiFill{T,1}) where {T,V}
    TV = promote_type(T,V)
    Vcat(getindex_value(f)/_p0(P),Zeros{TV}(∞))
end

_op_ldiv(::AbstractQuasiMatrix{V}, ::QuasiZeros{T,1}) where {T,V} = Zeros{promote_type(T,V)}(∞)

function _op_ldiv(P::AbstractQuasiMatrix{V}, f::Inclusion{T}) where {T,V}
    axes(P,1) == f || throw(DimensionMismatch())
    A,B,_ = recurrencecoefficients(P)
    TV = promote_type(T,V)
    c = inv(convert(TV,A[1]*_p0(P)))
    Vcat(-B[1]c, c, Zeros{TV}(∞))
end

_op_ldiv(P::AbstractQuasiMatrix, a::AbstractAffineQuasiVector) = a.A * _op_ldiv(P, a.x) + a.b * _op_ldiv(P, QuasiOnes{eltype(a)}(axes(P,1)))

# constants and polynomials such as x lie exactly in the span of an OP basis,
# so broadcasting them with an expansion, e.g. f .+ 1, gives an expansion
ContinuumArrays.expandsexactly_layout(::AbstractOPLayout, ::Union{ArrayLayouts.ScalarLayout,PolynomialLayout}, _, _) = true
for Typ in (:AbstractQuasiFill, :Inclusion, :AbstractAffineQuasiVector)
    @eval ContinuumArrays.exactexpansion_layout(::Union{OPLayout,MappedOPLayout}, P, a::$Typ) = P * _op_ldiv(P, a)
end


abstract type ClassicalOrthogonalPolynomial{T} <: OrthogonalPolynomial{T} end
isreal(::ClassicalOrthogonalPolynomial) = true

include("classical/hermite.jl")
include("classical/jacobi.jl")
include("classical/chebyshev.jl")
include("classical/ultraspherical.jl")
include("classical/connection.jl")
include("classical/laguerre.jl")
include("classical/fourier.jl")
include("roots.jl")

end # module
