# Troubleshooting

- A missing price or news file is expected in a clean clone: follow
  [data acquisition](data-acquisition.md). Protected data are ignored by Git.
- A labeled-data row-count error means the supplied file is not the canonical
  1,000-article set; do not pad or fabricate it.
- Empty scraper output usually indicates changed HTML, pagination, blocking, or
  selectors. Review the source site before changing the scraper.
- Hugging Face model loading requires network access or a prepared local cache.
- CUDA out-of-memory errors can be investigated with a separate smoke
  configuration. Do not reduce canonical settings or write test artifacts into
  paper output directories.
- The paper environment used Python 3.12.12. A different Python, CUDA, GPU, or
  library build may change numerical results even with fixed seeds.
