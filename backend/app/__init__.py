"""The Analytiq backend."""
import os

# One thread for each parallel section of the numeric libraries. Requests run
# in worker threads, where OpenMP starts a team of threads per worker and
# finds them outnumbering the processors; it then puts them to sleep and
# wakes them again at each of the thousands of short sections a model
# training has. On 4 processors a training took 12.0 s that takes 4.0 s with
# one thread (2,000 rows), and 12.5 s instead of 7.0 s (50,000 rows). Random
# forests still use every processor, through threads of their own. Set here
# because the libraries read it once, when they are loaded.
os.environ.setdefault("OMP_NUM_THREADS", "1")
