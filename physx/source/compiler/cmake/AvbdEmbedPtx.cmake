# Embed a null-terminated driver module in the SDK. Byte literals avoid the
# host compiler's string literal limit and require no external runtime asset.
if(NOT DEFINED NAME)
	set(NAME avbdPredictionPtx)
endif()
file(READ "${INPUT}" image HEX)
string(REGEX REPLACE "(..)" "0x\\1," image "${image}")
file(WRITE "${OUTPUT}" "static const unsigned char ${NAME}[] = {${image}0};\n")
