#pragma once

#if defined(_WIN32) || defined(__CYGWIN__)
    #if defined(TENSORFLEET_BUILDING_DLL)
        #define TF_API __declspec(dllexport)
    #else
        #define TF_API __declspec(dllimport)
    #endif
#else
    #define TF_API __attribute__((visibility("default")))
#endif
