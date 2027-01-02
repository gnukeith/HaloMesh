/* Minimal POSIX/util-linux libuuid ABI header used only when the host lacks
 * libuuid-devel (<uuid/uuid.h>) while libuuid.so.1 is present on the system.
 * Matches util-linux UUID_1.0 ABI required by XRT 2.25.00 <xrt/xrt_uuid.h>.
 */
#ifndef HALOMESH_COMPAT_UUID_H
#define HALOMESH_COMPAT_UUID_H

#ifdef __cplusplus
extern "C" {
#endif

typedef unsigned char uuid_t[16];

void uuid_clear(uuid_t uu);
int uuid_compare(const uuid_t uu1, const uuid_t uu2);
void uuid_copy(uuid_t dst, const uuid_t src);
int uuid_is_null(const uuid_t uu);
int uuid_parse(const char *in, uuid_t uu);
void uuid_unparse_lower(const uuid_t uu, char *out);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_COMPAT_UUID_H */
