I notice SDXL, right now generates the same image with the same prompt consistently. I always thought image models were non-deterministic, but there must be a fixed seed at play here.

While for the purposes of production, I should change this, this works perfectly for our optimizations:

Since we can reliably, repeatedly get the same result, it's up to autoresearch to optimize the model in the midde.

Consistent input -> clear metric -> consistent output means we're ready to take autoresearch for a spin!

## How do we evaluate images?
