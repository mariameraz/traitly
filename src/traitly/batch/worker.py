# traitly/batch/worker.py
import os
import time

from functools import partial
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from .structures import ImageAnalysisResult
from .helpers import _get_mp_context


def process_image_worker(
    img_path,
    *,
    analyzer_cls,
    config,
    analysis_options,
    save_images):
    """Process one image using the provided analyzer class."""

    start = time.perf_counter()
    filename = os.path.basename(img_path)

    try:
        analyzer = analyzer_cls(img_path)
        result = analyzer.process_batch_image(config=config, annotate=save_images, **analysis_options)

        if not isinstance(result, ImageAnalysisResult):
            raise TypeError("The analyzer must return an ImageAnalysisResult.")

        if not save_images:
            result.annotated_image = None

    except Exception as e:
        result = ImageAnalysisResult(error=str(e) or type(e).__name__)

    elapsed = time.perf_counter() - start

    return filename, elapsed, result


def iter_image_results(
    img_paths,
    *,
    analyzer_cls,
    config,
    analysis_options,
    save_images,
    num_workers):
    """Yield image results using sequential or parallel processing."""

    worker = partial(
        process_image_worker,
        analyzer_cls=analyzer_cls,
        config=config,
        analysis_options=analysis_options,
        save_images=save_images)

    # Sequential processing
    if num_workers == 1:
        for img_path in img_paths:
            yield worker(img_path)

        return

    # Parallel processing
    max_pending = num_workers * 4
    img_iter = iter(img_paths)

    with ProcessPoolExecutor(max_workers=num_workers, mp_context=_get_mp_context()) as executor:
        pending = set()

        for _ in range(min(max_pending, len(img_paths))):
            img_path = next(img_iter)
            pending.add(executor.submit(worker, img_path))

        while pending:

            done, pending = wait(pending, return_when=FIRST_COMPLETED)

            for future in done:
                yield future.result()

                try:
                    img_path = next(img_iter)
                    pending.add(executor.submit(worker, img_path))

                except StopIteration:
                    pass
