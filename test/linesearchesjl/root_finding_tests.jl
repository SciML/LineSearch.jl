# LineSearches.jl extension: Newton Raphson root-finding tests
using LineSearch, Test

module RootFinding

    using SciMLBase, DifferentiationInterface, ForwardDiff
    using SciMLBase: AbstractNonlinearProblem
    const DI = DifferentiationInterface

    function newton_raphson(prob::AbstractNonlinearProblem, ls)
        if SciMLBase.isinplace(prob)
            return newton_raphson_iip(prob, ls)
        else
            return newton_raphson_oop(prob, ls)
        end
    end

    function newton_raphson_oop(prob::AbstractNonlinearProblem, ls)
        u = copy(prob.u0)
        fu = prob.f(u, prob.p)

        ls_cache = init(prob, ls, fu, u)

        alphas = Float64[]
        iter = 0
        for _ in 1:100
            iter += 1

            maximum(abs, fu) < 1.0e-8 && return true, fu, u, iter, alphas

            J = DI.jacobian(prob.f, AutoForwardDiff(), u, Constant(prob.p))
            δu = -J \ fu

            ls_sol = solve!(ls_cache, u, δu)

            push!(alphas, ls_sol.step_size)
            @. u = u + ls_sol.step_size * δu

            fu = prob.f(u, prob.p)
        end

        return false, fu, u, iter, alphas
    end

    function newton_raphson_iip(prob::AbstractNonlinearProblem, ls)
        u = copy(prob.u0)
        fu = similar(u)
        fu2 = similar(u)
        prob.f(fu, u, prob.p)

        ls_cache = init(prob, ls, fu, u)

        alphas = Float64[]
        iter = 0
        for _ in 1:100
            iter += 1

            maximum(abs, fu) < 1.0e-8 && return true, fu, u, iter, alphas

            J = DI.jacobian(prob.f, fu2, AutoForwardDiff(), u, Constant(prob.p))
            δu = -J \ fu

            ls_sol = solve!(ls_cache, u, δu)

            push!(alphas, ls_sol.step_size)
            @. u = u + ls_sol.step_size * δu

            prob.f(fu, u, prob.p)
        end

        return false, fu, u, iter, alphas
    end

    export newton_raphson

end

using .RootFinding

@testset "LineSearches.jl: Newton Raphson" begin
    using LineSearches, SciMLBase
    using ADTypes, Tracker, ForwardDiff, Zygote, ReverseDiff, FiniteDiff

    @testset "OOP Problem" begin
        nlf(x, p) = x .^ 2 .- p
        nlp = NonlinearProblem(nlf, [-1.0, 1.0], [3.0])

        @testset for autodiff in (
                AutoTracker(), AutoForwardDiff(), AutoZygote(),
                AutoReverseDiff(), AutoFiniteDiff(),
            )
            @testset "method: $(nameof(typeof(method)))" for method in (
                    LineSearches.BackTracking(; order = 3),
                    StrongWolfe(),
                    HagerZhang(),
                    MoreThuente(),
                    Static(),
                )
                linesearch = LineSearchesJL(; method, autodiff)
                converged, fu, u, iter, alphas = newton_raphson(nlp, linesearch)

                @test fu ≈ [0.0, 0.0] atol = 1.0e-3
                @test abs.(u) ≈ sqrt.([3.0, 3.0]) atol = 1.0e-3
            end
        end
    end

    @testset "In-Place Problem" begin
        nlf(dx, x, p) = (dx .= x .^ 2 .- p)
        nlp = NonlinearProblem(nlf, [-1.0, 1.0], [3.0])

        @testset for autodiff in (
                AutoForwardDiff(), AutoReverseDiff(), AutoFiniteDiff(),
            )
            @testset "method: $(nameof(typeof(method)))" for method in (
                    LineSearches.BackTracking(; order = 3),
                    StrongWolfe(),
                    HagerZhang(),
                    MoreThuente(),
                    Static(),
                )
                linesearch = LineSearchesJL(; method, autodiff)
                converged, fu, u, iter, alphas = newton_raphson(nlp, linesearch)

                @test fu ≈ [0.0, 0.0] atol = 1.0e-3
                @test abs.(u) ≈ sqrt.([3.0, 3.0]) atol = 1.0e-3
            end
        end
    end
end

@testset "`reinit!` with new `stats` counts into them" begin
    using LineSearches, SciMLBase
    using ADTypes, ForwardDiff

    oop(u, p) = u .^ 2 .- p
    iip(fu, u, p) = (fu .= u .^ 2 .- p)
    u, p = [-1.0, 1.0], [3.0]
    fu = oop(u, p)
    du = -fu ./ (2 .* u)

    @testset "$(nameof(typeof(method))), $f" for method in (
                LineSearches.BackTracking(), StrongWolfe(), HagerZhang(),
                MoreThuente(), Static(),
            ), f in (oop, iip)
        alg = LineSearchesJL(; method, autodiff = AutoForwardDiff())
        prob = NonlinearProblem(f, u, p)
        fresh, old, new = (SciMLBase.NLStats(0, 0, 0, 0, 0) for _ in 1:3)
        solve!(init(prob, alg, fu, u; stats = fresh), u, du)
        @test fresh.nf > 0

        cache = init(prob, alg, fu, u; stats = old)
        SciMLBase.reinit!(cache; stats = new)
        solve!(cache, u, du)
        @test new.nf == fresh.nf
        @test old.nf == 0
    end
end
