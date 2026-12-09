# Embed a SPIR-V binary module in the SDK as a 4-byte-aligned byte array with exact size.
if(NOT DEFINED NAME)
	set(NAME avbdSlangSpv)
endif()
file(READ "${INPUT}" image HEX)
string(LENGTH "${image}" hexLen)
math(EXPR byteLen "${hexLen} / 2")
string(REGEX REPLACE "(..)" "0x\\1," image "${image}")
file(WRITE "${OUTPUT}" "alignas(4) static const unsigned char ${NAME}[] = {${image}};\nstatic const size_t ${NAME}Size = ${byteLen};\n")
