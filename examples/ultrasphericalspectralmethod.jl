using ClassicalOrthogonalPolynomials, Plots, SpecialFunctions, Test

###
# We can solve ODEs like the Airy equation
#
# u(-1) = airyai(-1)
# u(1) = airyai(1)
# u'' = x * u
#
# using the ultraspherical spectral method. 

T = Chebyshev() # solution basis
C = Ultraspherical(2) # rhs basis
x = axes(T,1) # function x on [-1..1]x
B = T[[-1,1],:] # boundary condition operator
D₂ = C \ diff(T,2) # 2nd derivative from T to C coefficients
X = C \ (x .* T) # multiply T coefficients by x and return C
A = [B; D₂-X] # the operator

c = A \ [airyai(-1); airyai(1); zeros(∞)] # Chebyshev T coefficients of Airy Ai
ai = T*c # Expansion of Airy Ai

@test ai[0.0] ≈ airyai(0.0)
plot(ai)

# we can do initial value conditions as well:

IC = [T[0,:]'; diff(T)[0:0,:]]
A = [IC; D₂-X]
c = A \ [airyai(0); airyaiprime(0); zeros(∞)]
ai = T*c # Expansion of Airy Ai
@test ai[0.0] ≈ airyai(0.0)
plot(ai)


##
# Lee & Greengard
# ε*u'' - x*u' + u = 0, u(-1) = 1, u(1) = 2
##

ε = 1/100

xD₁ = C \( x .* diff(T)) # x * T coefficients expanded in C
R = C\T # Map from T to C

A = [B; ε*D₂ - xD₁ + R]
c = A \ [1; 2; zeros(∞)]
u = T*c
plot(u)