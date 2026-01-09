
import pathway as pw
import sys

print(f"Pathway version: {pw.__version__}")

print("\n--- pw attributes ---")
print([x for x in dir(pw) if not x.startswith("_")])

if hasattr(pw, 'io'):
    print("\n--- pw.io attributes ---")
    print([x for x in dir(pw.io) if not x.startswith("_")])
else:
    print("\n pw.io does not exist")

if hasattr(pw, 'debug'):
    print("\n--- pw.debug attributes ---")
    print([x for x in dir(pw.debug) if not x.startswith("_")])

if hasattr(pw, 'xpacks'):
    print("\n--- pw.xpacks attributes ---")
    print([x for x in dir(pw.xpacks) if not x.startswith("_")])
