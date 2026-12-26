#include <string>

extern "C" {
    int add(int a, int b) {
        return a + b;
    }

    const char* greet_cpp(const char* name) {
        static std::string message;
        message = std::string("Hello, ") + (name ? name : "World") + "! This message is from C++.";
        return message.c_str();
    }
}
