"""
    canonize!(model, problem = ""; C, S, M, Q, b, m, p, i = 1, j = 1,
              zero_diagonal = false)

Constructs the canonical design matrix `A` = [`C` | `S`; `M` | `Q`], `b`,
`C_idx`, `S_idx`, `A_base` and `spec` of a `CLSPModel`; it is called by
`clsp()` and `solve!()` and is exported for advanced use (e.g. a
user-supplied `Q`).
"""
function canonize!(model::CLSPModel, problem::AbstractString = "";
                   C = nothing, S = nothing, M = nothing, Q = nothing,
                   b = nothing, m = nothing, p = nothing, i = 1, j = 1,
                   zero_diagonal = false)
    # (spec) Inputs of the fit specification
    spec = Dict{Symbol, Any}(:problem => String(problem), :C => C, :S => S,
                             :M => M, :m => m, :p => p, :i => i, :j => j,
                             :zero_diagonal => zero_diagonal)

    # (b) Ensure the right-hand side is defined
    b === nothing &&
        throw(CLSPError("Right-hand side vector b must be provided."))
    bvec = _vector(b, "b")

    C === nothing || (C = _matrix(C, "C"; row = true))
    S === nothing || (S = _matrix(S, "S"))
    M === nothing || (M = _matrix(M, "M"; row = true))
    Q === nothing || (Q = _matrix(Q, "Q"))
    lp = lowercase(problem)
    # (A) Option 1. AP (TM) problems with an optional zero diagonal
    if occursin("ap", lp) || occursin("tm", lp)
        (m === nothing || p === nothing) &&
            throw(CLSPError("Both m and p must be specified."))
        m, p = _whole(m, "m"), _whole(p, "p")
        i, j = _whole(i, "i"), _whole(j, "j")
        m % i == 0 ||
            throw(CLSPError("m = $m must be divisible by i = $i."))
        p % j == 0 ||
            throw(CLSPError("p = $p must be divisible by j = $j."))
        spec[:m], spec[:p] = m, p
        # construct the C block using Kronecker products (row-major cells)
        row_groups = kron(kron(Matrix(1.0I, m ÷ i, m ÷ i), ones(1, i)),
                          ones(1, p))
        col_groups = kron(ones(1, m), kron(Matrix(1.0I, p ÷ j, p ÷ j),
                                           ones(1, j)))
        C === nothing || size(C, 2) == size(row_groups, 2) ||
            throw(CLSPError("C must have $(size(row_groups, 2)) columns."))
        C = C === nothing ? vcat(row_groups, col_groups) :
                            vcat(row_groups, col_groups, C)
        # append the soft model rows x_kk = 0 to M, keep all rows (a known
        # cell and x_kk = 0 are both least-squares rows)
        if _flag(zero_diagonal, "zero_diagonal")
            M_flag = M === nothing || isempty(M)
            M_diag = zeros(min(m, p), m * p)
            for k in 1:min(m, p)
                M_diag[k, (k - 1) * p + k] = 1.0
            end
            n_C  = size(C, 1)
            # b holds the C and M rows only; the zeros are appended here
            n_rhs = n_C + (M_flag ? 0 : size(M, 1))
            length(bvec) == n_rhs ||
                throw(CLSPError("b must have $n_rhs rows (C and M; the " *
                                "$(min(m, p)) zero-diagonal rows are " *
                                "appended), got $(length(bvec))."))
            M    = M_flag ? M_diag : vcat(M, M_diag)
            bvec = M_flag ? vcat(bvec[1:min(n_C, length(bvec))],
                                 zeros(min(m, p))) :
                            vcat(bvec, zeros(min(m, p)))
        end
    end

    # (A) Option 2. CMLS and RP problems
    (occursin("cmls", lp) || occursin("rp", lp)) &&
        (C === nothing || M === nothing) &&
        throw(CLSPError("Both C and M must be provided."))

    # (A) Option 3. General problems
    C === nothing && M === nothing &&
        throw(CLSPError("At least one of C or M must be provided."))

    # (A) Convert missing blocks to conformable zero matrices
    n_col = C !== nothing ? size(C, 2) : size(M, 2)
    C = C !== nothing ? C : zeros(0, n_col)
    M = M !== nothing ? M : zeros(0, n_col)
    S = S !== nothing ? S : zeros(size(C, 1), 0)
    Q = Q !== nothing ? Q : zeros(size(M, 1), 0)

    size(C, 1) == size(S, 1) ||
        throw(CLSPError("C and S must have the same number of rows: " *
                        "$(size(C, 1)) vs $(size(S, 1))."))
    size(C, 2) == size(M, 2) ||
        throw(CLSPError("C and M must have the same number of columns: " *
                        "$(size(C, 2)) vs $(size(M, 2))."))
    size(M, 1) == size(Q, 1) ||
        throw(CLSPError("M and Q must have the same number of rows: " *
                        "$(size(M, 1)) vs $(size(Q, 1))."))
    # (spec) m, p of other problems only shape x: m·p = number of columns
    if !(occursin("ap", lp) || occursin("tm", lp))
        m === nothing || (m = _whole(m, "m"))
        p === nothing || (p = _whole(p, "p"))
        # m·p beyond typemax(Int) cannot match the columns (0: a mismatch)
        n_mp = try
            Base.checked_mul(something(m, 1), something(p, 1))
        catch e
            e isa OverflowError || rethrow()
            0
        end
        (n_mp == 0 || n_col % n_mp != 0 || (m !== nothing && p !== nothing &&
                               n_mp != n_col)) &&
            throw(CLSPError("m = $(something(m, "nothing")) and p = " *
                            "$(something(p, "nothing")) do not match the " *
                            "$n_col columns of C and M (x is m × p)."))
        spec[:m], spec[:p] = m, p
    end

    # (A) Pad C and Q with zeros and set `A`, `C_idx`, `S_idx`
    A = vcat(hcat(C, S, zeros(size(C, 1), size(Q, 2))),
             hcat(M, zeros(size(M, 1), size(S, 2)), Q))
    size(A, 1) == length(bvec) ||
        throw(CLSPError("The matrix A and vector b must have the same " *
                        "number of rows: A has $(size(A, 1)), but b has " *
                        "$(length(bvec))."))
    (all(isfinite, A) && all(isfinite, bvec)) ||
        throw(CLSPError("C, S, M, Q and b must be finite (no NaN or inf)."))
    model.A      = A
    model.b      = bvec
    model.C_idx  = (size(C, 1), size(C, 2))
    model.S_idx  = (size(C, 2) + 1, size(C, 2) + size(S, 2))

    # (A_base), (spec) Store the specification for later solves
    model.A_base = A
    model.spec   = spec
    model
end
