/* openvr_api.dll shadow stub (Windows export host).
 *
 * DEPLOYED BUT INEFFECTIVE — kept for the record.  SAPIEN's svulkan2
 * statically links the OpenVR client, so no openvr_api.dll is ever
 * loaded and this shadow never intercepts.  The working mechanism is
 * VR_PATHREG_OVERRIDE (set in tools/robotwin2_worlds.py::boot), which
 * makes the statically-linked client's path-registry lookup fail fast
 * without starting vrserver/vrmonitor.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* EVRInitError codes: any non-zero works; 108 = Init_NoServerForBackgroundApp */
#define STUB_INIT_ERROR 108

__declspec(dllexport) void* VR_Init(int32_t* peError, int32_t eApplicationType) {
    (void)eApplicationType;
    if (peError) *peError = STUB_INIT_ERROR;
    return (void*)0;
}

__declspec(dllexport) void* VR_InitInternal(int32_t* peError, int32_t eApplicationType) {
    (void)eApplicationType;
    if (peError) *peError = STUB_INIT_ERROR;
    return (void*)0;
}

__declspec(dllexport) void* VR_InitInternal2(int32_t* peError, int32_t eApplicationType, const char* pStartupInfo) {
    (void)eApplicationType; (void)pStartupInfo;
    if (peError) *peError = STUB_INIT_ERROR;
    return (void*)0;
}

__declspec(dllexport) int32_t VR_IsRuntimeInstalled(void) { return 0; }
__declspec(dllexport) int32_t VR_IsHmdPresent(void) { return 0; }
__declspec(dllexport) void VR_Shutdown(void) {}
__declspec(dllexport) void VR_ShutdownInternal(void) {}

__declspec(dllexport) void* VR_GetGenericInterface(const char* pchInterfaceVersion, int32_t* peError) {
    (void)pchInterfaceVersion;
    if (peError) *peError = STUB_INIT_ERROR;
    return (void*)0;
}

__declspec(dllexport) int32_t VR_GetInitToken(void) { return 0; }

__declspec(dllexport) const char* VR_GetVRInitErrorAsSymbol(int32_t error) {
    (void)error;
    return "Init_StubNoOpenVR";
}

__declspec(dllexport) const char* VR_GetVRInitErrorAsEnglishDescription(int32_t error) {
    (void)error;
    return "OpenVR shadow stub: VR disabled on the export host";
}

__declspec(dllexport) const char* VR_GetStringForHmdError(int32_t error) {
    (void)error;
    return "OpenVR shadow stub";
}

#ifdef __cplusplus
}
#endif
