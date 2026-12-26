def fibonacci(n):
    fib_sequence = [1, 1]
    while len(fib_sequence) < n:
        fib_sequence.append(fib_sequence[-1] + fib_sequence[-2])
    return fib_sequence

# Print the first 10 numbers of the Fibonacci sequence starting with 1
print(fibonacci(10)) 