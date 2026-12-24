import ctypes
from pathlib import Path

# Load the compiled C++ shared library
LIB_PATH = Path(__file__).resolve().parent / "libhelper.dylib"
cpp_lib = ctypes.CDLL(str(LIB_PATH))

cpp_lib.add.argtypes = [ctypes.c_int, ctypes.c_int]
cpp_lib.add.restype = ctypes.c_int

cpp_lib.greet_cpp.argtypes = [ctypes.c_char_p]
cpp_lib.greet_cpp.restype = ctypes.c_char_p


def greet_user(name: str) -> str:
    return f"Hello, {name}! Welcome to Python."


def greet_user_cpp(name: str) -> str:
    return cpp_lib.greet_cpp(name.encode("utf-8")).decode("utf-8")


def main():
    user_name = input("Enter your name: ").strip()

    if not user_name:
        user_name = "World"

    print(greet_user(user_name))
    print(greet_user_cpp(user_name))
    print(f"C++ add(2, 3) = {cpp_lib.add(2, 3)}")

    # Example loop
    for i in range(1, 4):
        print(f"Count: {i}")


if __name__ == "__main__":
    main()
