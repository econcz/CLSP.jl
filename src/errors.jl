"""
    CLSPError(message = "An error occurred in CLSP"; code = nothing)

Invalid inputs throw a `CLSPError` (fields `message` and `code`;
`as_dict(e)` returns them as a `Dict`), the counterpart of pyclsp's
*CLSPError* and rclsp's `clspError`, which can be caught selectively with
`try … catch e; e isa CLSPError || rethrow(); … end`. A numerical step that
does not reach its target issues a warning (see [Warnings and
Troubleshooting](https://github.com/econcz/CLSP.jl#warnings-and-troubleshooting)).

See the [Warnings and Troubleshooting](https://github.com/econcz/CLSP.jl#warnings-and-troubleshooting) section of the README for all messages.

# Examples
```julia
using CLSP
try
    clsp(problem = "ap", m = 2, p = 2, i = 3, b = [1, 2, 3, 3])
catch e
    e isa CLSPError || rethrow()
    println(e.message)                  # m = 2 must be divisible by i = 3.
end
```
"""
struct CLSPError <: Exception
    message::String
    code::Union{Nothing, Int, String}
end
CLSPError(message::AbstractString = "An error occurred in CLSP";
          code = nothing) = CLSPError(String(message), code)

function Base.showerror(io::IO, e::CLSPError)
    print(io, "CLSPError: ", e.message)
    e.code === nothing || print(io, " [Code: ", e.code, "]")
end

"""
    as_dict(e::CLSPError)

Return the error as a dictionary with the keys `"error"` and `"code"`.
"""
as_dict(e::CLSPError) = Dict{String, Any}("error" => e.message,
                                          "code"  => e.code)
