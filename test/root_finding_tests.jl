# Here we write out Newton Raphson and test integration with LineSearch.jl. Main tests are
# over at NonlinearSolve.jl and SimpleNonlinearSolve.jl
# Note: Enzyme tests are in a separate test group (test/enzyme/), LineSearches.jl tests in test/linesearchesjl/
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

@testset "Native Line Search: Newton Raphson" begin
    using SciMLBase
    using ADTypes, Tracker, ForwardDiff, Zygote, ReverseDiff, FiniteDiff

    @testset "OOP Problem" begin
        nlf(x, p) = x .^ 2 .- p
        nlp = NonlinearProblem(nlf, [-1.0, 1.0], [3.0])

        @testset "method: $(nameof(typeof(method)))" for method in (
                LiFukushimaLineSearch(),
                NoLineSearch(0.5),
                GoldenSection(; tol = 1.0e-4),
                RobustNonMonotoneLineSearch(),
                RobustNonMonotoneLineSearch(; M = 1), #strictly monotonous case
                RobustNonMonotoneLineSearch(; M = 15),
            )
            converged, fu, u, iter, alphas = newton_raphson(nlp, method)

            @test fu ≈ [0.0, 0.0] atol = 1.0e-1
            @test abs.(u) ≈ sqrt.([3.0, 3.0]) atol = 1.0e-1
        end

        @testset for autodiff in (
                AutoTracker(), AutoForwardDiff(), AutoZygote(),
                AutoReverseDiff(), AutoFiniteDiff(),
            )
            @testset "method: $(nameof(typeof(method)))" for method in (
                    BackTracking(; order = Val(3), autodiff),
                    ArmijoLineSearch(; autodiff),
                    BackTracking(; order = Val(2), autodiff),
                    StrongWolfeLineSearch(; autodiff),
                )
                converged, fu, u, iter, alphas = newton_raphson(nlp, method)

                @test fu ≈ [0.0, 0.0] atol = 1.0e-3
                @test abs.(u) ≈ sqrt.([3.0, 3.0]) atol = 1.0e-3
            end
        end
    end

    @testset "In-Place Problem" begin
        nlf(dx, x, p) = (dx .= x .^ 2 .- p)
        nlp = NonlinearProblem(nlf, [-1.0, 1.0], [3.0])

        @testset "method: $(nameof(typeof(method)))" for method in (
                LiFukushimaLineSearch(),
                NoLineSearch(0.5),
                GoldenSection(; tol = 1.0e-4),
                RobustNonMonotoneLineSearch(),
                RobustNonMonotoneLineSearch(; M = 1), #strictly monotonous case
                RobustNonMonotoneLineSearch(; M = 15),
            )
            converged, fu, u, iter, alphas = newton_raphson(nlp, method)

            @test fu ≈ [0.0, 0.0] atol = 1.0e-1
            @test abs.(u) ≈ sqrt.([3.0, 3.0]) atol = 1.0e-1
        end

        @testset for autodiff in (
                AutoForwardDiff(), AutoReverseDiff(), AutoFiniteDiff(),
            )
            @testset "method: $(nameof(typeof(method)))" for method in (
                    BackTracking(; order = Val(3), autodiff),
                    ArmijoLineSearch(; autodiff),
                    BackTracking(; order = Val(2), autodiff),
                    StrongWolfeLineSearch(; autodiff),
                )
                converged, fu, u, iter, alphas = newton_raphson(nlp, method)

                @test fu ≈ [0.0, 0.0] atol = 1.0e-3
                @test abs.(u) ≈ sqrt.([3.0, 3.0]) atol = 1.0e-3
            end
        end
    end
end

@testset "RobustNonMonotoneLineSearch: reinit! discards the previous residuals" begin
    using ForwardDiff, LinearAlgebra, SciMLBase, StaticArrays

    # Spectral residual iteration; the history decides which steps are accepted.
    function spectral_steps(ls_cache, prob)
        (; f, p, u0) = prob
        residual(u) = SciMLBase.isinplace(prob) ? (r = similar(u); f(r, u, p); r) : f(u, p)
        u, fu, σ, alphas = u0, residual(u0), 1.0, Float64[]
        while norm(fu) > 1.0e-10 && length(alphas) < 50
            du = -σ .* fu
            sol = solve!(ls_cache, u, du)
            push!(alphas, sol.step_size)
            u_new = u .+ sol.step_size .* du
            fu_new = residual(u_new)
            σ = dot(u_new .- u, u_new .- u) / dot(u_new .- u, fu_new .- fu)
            u, fu = u_new, fu_new
            LineSearch.callback_into_cache!(ls_cache, fu)
        end
        return alphas, u
    end

    cube(u, p) = u .^ 3 .- p
    cube!(fu, u, p) = (fu .= u .^ 3 .- p; nothing)

    @testset "$f, M = $M, n_exp = $n_exp" for f in (cube, cube!), M in (1, 10), n_exp in (1, 2)
        # The default `η` is infinite on the first step; this one is finite.
        alg = RobustNonMonotoneLineSearch(;
            M, n_exp, η_strategy = (fn₁, n, u, fu) -> fn₁ / (n + 1)^2
        )
        start(prob) = init(prob, alg, prob.u0 .^ 3 .- prob.p, prob.u0)
        prob_a = NonlinearProblem(f, [300.0, -200.0], 1.0e6)
        prob_b = NonlinearProblem(f, [3.0, -2.0], 2.0)

        fresh = spectral_steps(start(prob_b), prob_b)
        @test any(!=(1), fresh[1])
        @test last(fresh) ≈ fill(cbrt(2.0), 2)

        cache = start(prob_a)
        spectral_steps(cache, prob_a)
        SciMLBase.reinit!(cache; p = prob_b.p)
        @test spectral_steps(cache, prob_b) == fresh

        # a failed search along a non-finite direction leaves no trace
        SciMLBase.reinit!(cache; p = prob_b.p)
        @test solve!(cache, prob_b.u0, [NaN, 1.0]).retcode == ReturnCode.Failure
        @test spectral_steps(cache, prob_b) == fresh

        # also when a step is recorded before the next search
        SciMLBase.reinit!(cache; p = prob_b.p)
        solve!(cache, prob_b.u0, [NaN, 1.0])
        fresh_cache = start(prob_b)
        for c in (cache, fresh_cache)
            LineSearch.callback_into_cache!(c, prob_b.u0 .^ 3 .- prob_b.p)
        end
        @test spectral_steps(cache, prob_b) == spectral_steps(fresh_cache, prob_b)
    end

    @testset "at a root, reinit! = $reused" for reused in (false, true)
        u_init = reused ? [3.0, -2.0] : [1.0, 1.0]
        prob = NonlinearProblem(cube, u_init, 1.0)
        cache = init(prob, RobustNonMonotoneLineSearch(), cube(u_init, 1.0), u_init)
        reused && SciMLBase.reinit!(cache)
        @test solve!(cache, [1.0, 1.0], [0.0, 0.0]).retcode == ReturnCode.Success
    end

    @testset "merit underflows away from a root, nsteps = $nsteps" for nsteps in (0, 1)
        small(u, p) = 1.0f-24 .* (u .- p)
        u, p = Float32[3, 2], 1.0f0
        cache = init(NonlinearProblem(small, u, p), RobustNonMonotoneLineSearch(), small(u, p), u)
        nsteps == 1 && LineSearch.callback_into_cache!(cache, small(u, p))
        sol = solve!(cache, u, p .- u)
        @test sol.step_size == 1
        @test sol.retcode == ReturnCode.Success
    end

    @testset "without callback_into_cache! the merit from init stays the reference" begin
        alg = RobustNonMonotoneLineSearch(; η_strategy = (fn₁, n, u, fu) -> fn₁ / (n + 1)^2)
        cache = init(NonlinearProblem((u, p) -> u, [4.0]), alg, [4.0], [4.0])
        @test solve!(cache, [1.0], [1.0]).step_size == 1
    end

    @testset "Dual u on a Float64 cache, $(typeof(u)), reinit! = $reused" for
        u in (3.0, SA[3.0, -2.0]), reused in (false, true)

        alg = RobustNonMonotoneLineSearch(; η_strategy = (fn₁, n, u, fu) -> fn₁ / (n + 1)^2)
        start(u) = init(NonlinearProblem(cube, u, 2.0), alg, cube(u, 2.0), u)
        α = solve!(start(u), u, -cube(u, 2.0)).step_size
        @test α < 1
        cache = start(reused ? 100 * u : u)
        reused && SciMLBase.reinit!(cache)
        u_dual = ForwardDiff.Dual.(u, 1.0)
        @test ForwardDiff.value(solve!(cache, u_dual, -cube(u_dual, 2.0)).step_size) ≈ α
        # the dual search leaves the cache usable for a plain one
        @test solve!(cache, u, -cube(u, 2.0)).step_size == α
    end

    @testset "non-finite first direction, then a recorded step" begin
        u = [3.0, -2.0]
        fu = cube(u, 2.0)
        cache = init(NonlinearProblem(cube, u, 2.0), RobustNonMonotoneLineSearch(), fu, u)
        @test solve!(cache, u, [NaN, 1.0]).retcode == ReturnCode.Failure
        LineSearch.callback_into_cache!(cache, fu)
        @test solve!(cache, u, -fu).step_size ≈ 0.1
    end
end

@testset "Native Strong Wolfe edge cases" begin
    quadratic_eval(α) = (0.5 * (α - 1.0)^2, α - 1.0)

    @testset "initial convergence" begin
        ϕ_0, dϕ_0 = quadratic_eval(0.0)
        α, ok = LineSearch._sw_search(quadratic_eval, ϕ_0, dϕ_0, 1.0e-4, 0.9, 1.0, 4.0, 10, 10)

        @test ok
        @test α ≈ 1.0
    end

    @testset "initial need for bracketing" begin
        ϕ_0, dϕ_0 = quadratic_eval(0.0)
        α, ok = LineSearch._sw_search(
            quadratic_eval, ϕ_0, dϕ_0, 1.0e-4, 0.1, 0.25, 4.0, 10, 10
        )

        @test ok
        @test α ≈ 1.0
        @test α > 0.25
    end

    @testset "initial point is on the upward slope" begin
        uphill_eval(α) = (0.5 * (α + 1.0)^2, α + 1.0)
        ϕ_0, dϕ_0 = uphill_eval(0.0)
        α, ok = LineSearch._sw_search(uphill_eval, ϕ_0, dϕ_0, 1.0e-4, 0.9, 1.0, 4.0, 10, 10)

        @test !ok
        @test α == 0.0
    end

    @testset "initial trial has already passed the minimum" begin
        ϕ_0, dϕ_0 = quadratic_eval(0.0)
        α, ok = LineSearch._sw_search(
            quadratic_eval, ϕ_0, dϕ_0, 1.0e-4, 0.1, 3.0, 4.0, 10, 10
        )

        @test ok
        @test α ≈ 1.0
        @test α < 3.0
    end

    @testset "nonfinite trial values" begin
        nonfinite_eval(α) = α > 2.0 ? (Inf, Inf) : quadratic_eval(α)
        ϕ_0, dϕ_0 = nonfinite_eval(0.0)
        α, ok = LineSearch._sw_search(
            nonfinite_eval, ϕ_0, dϕ_0, 1.0e-4, 0.1, 3.0, 4.0, 10, 10
        )

        @test ok
        @test isfinite(α)
        @test 0.0 < α <= 2.0
    end
end

@testset "BackTracking step stays finite once Float32 interpolation underflows" begin
    using CommonSolve: init, solve!
    using SciMLBase: NonlinearProblem
    using ADTypes: AutoForwardDiff
    import ForwardDiff

    # The residual jumps from 1 to 2 past u = 0, so no positive step passes Armijo. The shrinking
    # trial steps underflow the cubic's divisor, and its NaN minimizer must not become the step.
    r(u, p) = ifelse.(u .> 0, 2.0f0, 1.0f0)
    u0 = Float32[0]
    cache = init(NonlinearProblem(r, u0), BackTracking(; autodiff = AutoForwardDiff()), r(u0, nothing), u0)
    sol = solve!(cache, u0, Float32[1]; ϕ0 = 0.5f0, dϕ0 = 0.0f0)
    @test isfinite(sol.step_size)
end

@testset "Static Strong Wolfe residual mode" begin
    using CommonSolve: init, solve!
    using SciMLBase: NonlinearProblem, ReturnCode

    # Residual r(u)=u-1; merit ½‖r‖². Static path expects grad_f = Jᵀr = u-1.
    r(u, p) = u - 1
    grad_f(u, p) = u - 1

    @testset "successful residual search" begin
        u0 = 0.0
        nlp = NonlinearProblem(r, u0)
        cache = init(
            nlp, StrongWolfeLineSearch(; c2 = 0.1, α_init = 0.1, α_max = 4.0),
            r(u0, nothing), u0; grad_f
        )

        @test cache isa LineSearch.StaticStrongWolfeLineSearchCache
        @test cache.mode isa LineSearch._ResidualMerit

        du = -grad_f(u0, nothing)
        sol = solve!(cache, u0, du)
        @test sol.retcode == ReturnCode.Success
        @test sol.step_size ≈ 1.0
    end

    @testset "failure returns α_init not last trial α" begin
        # Bracketing runs out of iterations before reaching the root.
        u0 = 2.0
        α_init = 0.05
        nlp = NonlinearProblem(r, u0)
        cache = init(
            nlp,
            StrongWolfeLineSearch(; c2 = 1.0e-8, α_init, α_max = 4.0, maxiters = 3),
            r(u0, nothing), u0; grad_f
        )

        du = -grad_f(u0, nothing)
        sol = solve!(cache, u0, du)
        @test sol.retcode == ReturnCode.Failure
        @test sol.step_size == α_init
    end
end

@testset "`reinit!` with new `stats` counts into them" begin
    using SciMLBase

    oop(u, p) = u .^ 2 .- p
    iip(fu, u, p) = (fu .= u .^ 2 .- p)
    u, p = [-1.0, 1.0], [3.0]
    fu = oop(u, p)
    du = -fu ./ (2 .* u)

    @testset "$(nameof(typeof(alg))), $f" for alg in (
                LiFukushimaLineSearch(), RobustNonMonotoneLineSearch(),
            ), f in (oop, iip)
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

@testset "BackTracking cubic step with a tiny cubic coefficient in Float32" begin
    # ϕ(α) = 1 - 1e-3 α + α² + 1e-6 α³ at α = 1 and 1/2; its minimizer is α ≈ 5e-4.
    α = LineSearch.compute_alpha_backtracking(Val(3), Float32, -1.0f-3, 1.0f0, 1.999001f0, 1.2495002f0, 1.0f0, 0.5f0)
    @test α ≈ 5.0f-4 rtol = 1.0f-3
end
