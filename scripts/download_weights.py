"""Download pretrained YOLOX ONNX weights into weights/.

Steps:
1. Read the model name from the command line; exit with an error message if it is not a known
   YOLOX model.
2. If weights/<file>.onnx already exists, stop: nothing to download.
3. Download from the YOLOX GitHub release into weights/<file>.onnx.part, keeping the server's
   filename.
4. Check the .part file size against the size the server reports.
5. If the sizes match, rename .part to the final name.
6. On a failed download or size mismatch, retry up to 5 times; after the last attempt fails,
   delete the .part file and exit with an error.
"""

# A module docstring is a plain string at the top of the file. Python stores it as
# `__doc__`, and tools (help pages, your editor) display it. It is a normal string
# literal, just written with triple quotes so it can span several lines.
import argparse
import urllib.error
from pathlib import Path
from urllib.request import urlretrieve

# Module-level constants. Uppercase names are the Python convention for values that
# never change while the program runs. Writing them once here means every function
# below reads the same value, and you only edit it in one place.
RELEASE_BASE_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
MAX_ATTEMPTS = 5

# `__file__` is a variable Python fills in automatically with the path of the script
# being run, for example "scripts/download_weights.py" or an absolute path.
# `.resolve()` turns that into an absolute path, and `.parent` gives the folder that
# contains the file (here `scripts/`); `.parent` again gives the repo root. The `/`
# operator on `Path` objects joins paths the way `os.path.join` does, but reads like
# the separator you type in a shell: `root / "weights"` is `root/weights`.
# Using the script's own location means the result does not depend on the folder
# you happened to be standing in when you ran the command.
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"


def download_model(url: str, part: Path) -> bool:
    """Download one URL into `part` and check the downloaded size.

    Inputs:
        url:  the address to download from.
        part: the local file the bytes are written to (overwritten if present).

    Returns:
        True if the file on disk is exactly the size the server's Content-Length
        header reports, otherwise False.

    Side effects:
        Writes (or overwrites) `part` on disk. Prints nothing and never exits.
    """
    # The `try` block runs normally, and if one of the named exceptions is raised
    # inside it, Python jumps to the matching `except` instead of stopping the
    # program with a traceback.
    try:
        # `urlretrieve` saves the URL's bytes to the file named in its second argument
        # and returns a (filename, headers) tuple. The `_` below is a normal variable,
        # but writing `_` is the convention for "I must unpack this slot to reach the
        # next one, and I do not care about its value". `headers` behaves like a dict:
        # its keys are the header names the server sent.
        _, headers = urlretrieve(url, part)
    # `urllib.error.URLError` covers network failures such as DNS errors and refused
    # connections, and it also covers its subclasses `HTTPError` (a server answering
    # with an error status like 404) and `ContentTooShortError` (a cut-short
    # transfer). We catch only these, never everything (`except Exception` would also
    # hide real bugs in this code).
    except urllib.error.URLError:
        return False

    # `urlretrieve` itself raises `urllib.error.ContentTooShortError` (a `URLError`
    # subclass) when fewer bytes than Content-Length arrive; the size check below is
    # a second, explicit check of step 4. If the server sent no Content-Length
    # header, `headers["..."]` would raise `KeyError`, so we ask with `.get`, which
    # returns None when the name is absent.
    expected_size = headers.get("Content-Length")
    if expected_size is None:
        return False

    # `headers` values are strings, so turn the size into an integer before comparing.
    # `part.stat().st_size` is the number of bytes actually written to disk.
    return int(expected_size) == part.stat().st_size


def main() -> None:
    """Parse the model name, download the weights if needed, and report the result.

    Inputs:
        None; the model name comes from the command line.

    Returns:
        None.

    Side effects:
        Prints one line when the weights already exist, creates the weights
        directory, and downloads or removes files under it. Exits with a non-zero
        status when the download fails.
    """
    # `argparse` reads the words typed after the script name and checks them against
    # the rules we declare. `description=` is the sentence shown by `--help`.
    parser = argparse.ArgumentParser(description="Input a model size to download.")
    # `add_argument` with one string adds a positional argument: the user must type
    # it, without a flag name. `type=str.lower` is a function applied to the typed
    # text, so "S" becomes "s". `choices=[...]` rejects any value outside the list
    # with an error message and a non-zero exit status. `help=` is the text shown
    # next to this argument in `--help`.
    parser.add_argument(
        "model",
        type=str.lower,
        choices=["nano", "tiny", "s", "m", "l", "x"],
        help="YOLOX model size",
    )
    # `parse_args()` does the parsing and returns a namespace object whose attributes
    # are the argument names, so `args.model` is the chosen size.
    args = parser.parse_args()

    # The release uses the model name as its download filename, e.g. `yolox_s.onnx`.
    filename = f"yolox_{args.model}.onnx"
    # Combining `Path` objects with `/` keeps the joins portable and readable.
    target = WEIGHTS_DIR / filename
    # The temporary file gets its own name ending in `.part`. It is renamed to
    # `target` only after the size check passes, so a half-downloaded file is never
    # mistaken for a complete one.
    part = Path(f"{target}.part")
    # An f-string is a string literal prefixed with `f`. Any expression inside curly
    # braces is evaluated and its result is inserted into the text, which is shorter
    # and safer than joining strings with `+` and `str()`.
    url = f"{RELEASE_BASE_URL}/{filename}"

    # If the finished file is already there, there is nothing to do. Printing a line
    # and leaving early keeps repeated runs fast and predictable.
    if target.exists():
        print(f"{target} already exists, nothing to do.")
        # `raise SystemExit(0)` ends the program immediately with status 0. Unlike
        # `return`, it stops from inside any function; 0 is the convention for success.
        raise SystemExit(0)

    # The weights folder is not stored in version control, so a fresh checkout does
    # not have it. `mkdir` creates it. `parents=True` also creates missing parent
    # folders, and `exist_ok=True` means "do nothing rather than error if it exists".
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # `for ... else` runs the loop body up to `MAX_ATTEMPTS` times. The `else` block
    # runs only if the loop finishes without hitting `break`. Here `break` means the
    # download succeeded, so reaching `else` means every attempt failed. The loop
    # variable is `_` because the attempt number is not used.
    for _ in range(MAX_ATTEMPTS):
        if download_model(url, part):
            # Rename the checked temporary file to its final name, then leave the loop.
            part.rename(target)
            break

    # Only reached when the loop ran out of attempts without a `break`.
    else:
        # Remove any leftover partial file. `missing_ok=True` makes `unlink` succeed
        # even when the file was never created, for example if the first attempt
        # failed before any bytes were written.
        part.unlink(missing_ok=True)
        # `raise SystemExit` with a string prints the message to standard error and
        # exits with status 1, so scripts and shells can tell the run failed.
        raise SystemExit(
            f"Could not download {filename} after {MAX_ATTEMPTS} attempts."
        )


# When Python runs this file directly, it sets the module's `__name__` to
# "__main__". When another file imports it, `__name__` is the module name instead.
# The guard below therefore runs `main()` only from the command line, so importing
# the module in a shell or from tests has no side effects.
if __name__ == "__main__":
    main()
