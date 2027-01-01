..
  This file is updated by setup.py. Do not edit.

Revisions
=========

2027.1.1

- Reject object arrays as codec input and output buffers (#169, security).
- Reject out-of-range data and > 25 bits in jpeg2k_encode (breaking).
- Return all channels, contiguous by default, from jpegxl_decode (breaking).
- Change jpegxl_encode default transfer for uint16 to sRGB (breaking).
- Change jpeg2k_decode to not apply ICC profiles by default (breaking).
- Remove unused usecontainer parameter from jpegxl_encode_jpeg (breaking).
- Avoid growing lz4_decode output on corrupt data (requires lz4 >= 1.11.0).
- Raise NotImplementedError from info functions of codecs without info.
- Add iccprofile to PNG, APNG, WEBP, JPEG2K, JPEGXR, and JPEGXL encoders.
- Add iccprofile to jpegxr_info.
- Add ratio and subsampling parameters to jpeg2k_encode.
- Add keepcolorspace parameter to jpeg2k_decode.
- Add extrasample, extradistance, and frames parameters to jpegxl_encode.
- Add planar and hasalpha parameters to jpegxl_decode and jpegxl_info.
- Support JXL and JP2000 compression in tiff_encode (requires libtiff > 4.7.2).
- Support BLIZZ codec in BLOSC2 (requires c-blosc2 >= 3.10.0).
- Support more chroma subsampling modes in jpeg2k_decode.
- Support contiguous extra samples and planar RGB in jpegxl_encode.
- Support arrays with incompatible strides in PNG and JPEG encoders.
- Fix PNG and JPEG encoders for arrays with leading singleton dimensions.
- Fix (a)png_decode failing on bad chunks after image data (regression).
- Fix tiff_encode ignoring level for LERC compression without subcodec.
- Fix tiff_encode silently writing invalid data with unknown codecs.
- Fix CCITT 2D decoding of zero-length runs (#167).
- Fix JPEG2K stream seek/skip bounds and check component data (security).
- Fix jpeg2k_encode lossless RGB not being lossless for extreme input.
- Fix jpeg2k_encode overflow at > 16 bits with too many resolutions.
- Fix jpeg2k_decode applying ICC profiles to grayscale images > 8-bit.
- Fix htj2k_decode integer wraparound of out-of-range samples (#171).
- Fix ljpeg_decode crash on scan without Huffman table (security).
- Fix ljpeg_decode handling of fill bytes and other SOF markers.
- Fix lz4h5_encode crash with blocksize < 1 (#168).
- Improve documentation.

2026.11.11

- Rename JPEG8 codec to JPEG and deprecate JPEG8 alias (breaking).
- Rename codec parameter of imread and imwrite to imagecodec (breaking).
- Rename ultrahdr_encode_jpeg parameters and metadata keys (breaking).
- Move Brunsli JPEG transcoding to brunsli_encode_jpeg/decode_jpeg (breaking).
- Remove LJPEG fallback from jpeg_decode and jpeg_encode (breaking).
- Remove Python bz2 module fallback from bz2_encode and bz2_decode.
- Remove RGB565 color spaces from JPEG and MOZJPEG codecs (breaking).
- Remove planar auto-detection in jpeg2k_encode and htj2k_encode (breaking).
- Reject read-only output arrays in decoders (breaking).
- Return 1D uint8 view or byte memoryview of user-provided out (breaking).
- Reject bitspersample > 26 in jpeg2k_encode (breaking).
- Reject invalid colorspace and subsampling in JPEG encoders (breaking).
- Reject non-identity cICP matrix coefficients in PNG/APNG encoders (breaking).
- Reject non-contiguous output arrays in cms_transform (breaking).
- Reject unused whitepoint and primaries arguments in cms_profile (breaking).
- Reject unknown codec names in register_codecs.
- Reject object and zero itemsize dtypes in array codecs.
- Change imread return_codec parameter to info (breaking).
- Change integer out parameter to exact output size in all encoders (breaking).
- Change mozjpeg_decode to alias of jpeg_decode (breaking).
- Change jpegxl_encode/decode_jpeg options to keyword-only (breaking).
- Change BLOSC2/B2ND parameters and enums to match python-blosc2 (breaking).
- Change packints to pack 16, 32, and 64-bit integers big-endian (breaking).
- Change webp_encode default to lossy if level is specified (breaking).
- Change htj2k_encode resolutions to number of resolution levels (breaking).
- Change ISAL.COMPRESSION.SPEED to level 0 (breaking).
- Change numcodecs Jpegxl lossless default to None (breaking).
- Change meshopt_encode default level to 2 and use vertex codec v1.
- Change ultrahdr_encode default gainmap scale to library default.
- Change b2nd_decode to disable threading.
- Change BMP, PCX, and TGA codecs to thread-safe C libraries.
- Change imread to try APNG for PNG and WIC for camera raw files.
- Change AVIF creation times and cms_profile creation date to constant.
- Derive jpeg2k_encode default colorspace from image layout (breaking).
- Derive jpeg2k_encode color samples from colorspace parameter.
- Derive JPEG default color space from CMYK and extended RGB input.
- Convert CIELab to RGB in jpeg2k_decode (breaking).
- Add JPEGLI codec based on jpegli library (Windows only).
- Add iminfo function and info functions to many codecs.
- Add imagecodecs.typing module with type aliases.
- Add JpegCodec implementing the zarr-extensions jpeg spec.
- Add more filters and codecs to BLOSC2/B2ND (#163).
- Add jpeg_transcode and jpeg_merge functions (#160).
- Add scale parameter to jpeg_decode (#159).
- Add iccprofile parameter to JPEG, MOZJPEG, AVIF, and HEIF encoders.
- Add hasalpha parameter to HEIF and JPEGXL encoders.
- Add whitepoint and gamma parameters to jpegxl_encode.
- Add primaries, transfer, whitepoint, and gamma parameters to jpegxl_decode.
- Add planar parameter to jpegls_encode and jpegls_decode functions.
- Add pixelformat parameter to jpegxr_decode.
- Add extrasample parameter to jpeg2k_encode and write JP2 alpha channels.
- Add option to create wavpack correction data.
- Add hc parameter to lz4h5_encode.
- Add byteorder parameter to PixarLog codecs.
- Add displayp3, rec2020, sgray profiles and named curves to cms_profile.
- Add new encoder parameters to numcodecs and zarr codecs.
- Support typed contiguous output buffers in byte decompressors.
- Support negative index in AVIF, HEIF, APNG, and EXR decoders (breaking).
- Support non-native byte order input in most array codecs.
- Support non-native byte order output in PCODEC, SPERR, and SZ3 decoders.
- Support bytes-like ICC profiles in CMS functions.
- Support short and prefixed codec names in register_codecs.
- Support LERC blobs that use noData values (via lerc_decode_4D).
- Support interrupting zopfli_encode.
- Support zero delay and combined filters in APNG/PNG.
- Support more DDS DX10 formats.
- Support multi-member and padded GZIP streams and raw DEFLATE without size.
- Support uniformly subsampled components in jpeg2k_decode.
- Support 16-bit gray, 16-bit RGB, and gray-alpha images in spng_decode.
- Support 15/16-bit colormaps and right-to-left images in tga_decode.
- Support negative minexp, non-native byte order, and dtype strings in ZFP.
- Improve parameter validation, error messages, and check functions.
- Improve documentation.
- Improve type hints.
- Fix image layout of samples misinterpreted as frames.
- Fix zarr/numcodecs codecs shape handling, serialization, and Cms metadata.
- Fix photometric enum handling in HEIF, JPEGXL, APNG, and TIFF encoders.
- Fix RGBE, ULTRAHDR, QUANTIZE, and TIFF colormap with non-native byte order.
- Fix silent truncation and wrong checksums with data larger than 4 GB.
- Fix silent data truncation in LZMA, LZ4F, LZ4H5, BZ2, SZIP, and AEC codecs.
- Fix JPEGXR, JPEGXS, LJPEG encoders silently truncating output to small out.
- Fix decoding concatenated streams in LZMA and BZ2 codecs.
- Fix decoding highly compressible data in LZ4, Brotli, and AEC codecs.
- Fix crashes, out-of-bounds access, and writes to read-only buffers in IMCD.
- Fix aec_encode signedness of int8 and byte-order prefixed buffers.
- Fix apng_decode alpha compositing and apng_encode delays > 65535 ms.
- Fix (a)png_decode accepting truncated input or missing IEND chunk.
- Fix interlace handling in png_decode and apng_decode.
- Fix bitshuffle codecs ignoring itemsize of numpy arrays (breaking).
- Fix bmp_decode of bitfields not 8 bits and segfaults with zero channel mask.
- Fix CCITT decoders with 1D, ND, or buffer output.
- Fix ccittfax4_decode infinite loop on crafted input (#158).
- Fix cms_transform of gray volumes and big-endian floats, cms_info of v4.
- Fix thread-safety of error logging in cms_transform and cms_profile_validate.
- Fix decoding DDS cubemaps, texture arrays, and odd-sized textures.
- Fix eer_decode dropping last code and with invalid parameters (#162).
- Fix exr_encode default DWA and LJ2K compression levels.
- Fix float24_encode rounding overflow and directed rounding of large values.
- Fix gif_encode color resolution and gif_decode disposal and frame index.
- Fix h5checksum functions ignoring value and racing CRC table (breaking).
- Fix heif_decode of monochrome images.
- Fix isal_decode ignoring checksum errors and isal_crc32c non-standard values.
- Fix jpegsof3_decode OOB reads, uint8 wraparound, zero dimensions (#157).
- Fix ljpeg_decode and jpegsof3_decode ignoring point transform.
- Fix ljpeg_decode returning wrong samples with restart intervals.
- Fix jpegxl_decode returning uninitialized frames with invalid index.
- Fix jpegxs_decode hanging on truncated codestreams.
- Fix jpegxs_encode silently corrupting data deeper than 14 bits (breaking).
- Fix lzham_encode, lzfse_decode, and lzf_decode failing on specific data.
- Fix lzw_decode output truncation beyond 4 GB.
- Fix meshopt_decode ignoring shape and dtype if out is specified.
- Fix quanttable and progressive parameters of mozjpeg_encode.
- Fix packbits_encode quadratic runtime and silently truncated output.
- Fix pcodec_encode failing with small pagesize.
- Fix pglz_decode truncating output and reading past input (breaking).
- Fix pixarlog_decode returning uninitialized rows and failing on long strips.
- Fix plio_encode silently truncating floats.
- Fix quantize_encode corrupting non-finite values and with too large nsd.
- Fix rcomp_encode crash with nblock <= 0 and too small output estimate.
- Fix rgbe_encode/decode output size and dtype, read-only out, invalid values.
- Fix snappy_encode requiring level argument.
- Fix sperr_decode of single-slice 3D data, short headers, and ignored dtype.
- Fix sz3_decode heap overflow and uninitialized output with mismatched shape.
- Fix tiff_encode writing non-deterministic gap bytes.
- Fix tiff_decode silently accepting incomplete strip data.
- Fix wavpack_encode of unsigned and non-native byte order data (breaking).
- Fix webp_encode out-of-bounds reads with leading frame dimensions.
- Fix WIC pixel formats, frame shapes, and conversion crashes (breaking).
- Fix zfp_decode of data with full header when shape and dtype are specified.
- Fix ZSTD1 and CHUNKED codecs with empty, truncated, or plain Zstd data.
- Fix memory safety issues (buffer overflow, memory leaks, etc).
- Fix many other issues.

2026.10.10

- Reject 0-D input to array codecs (#151, breaking).
- Reject bitspersample outside dtype range (breaking).
- Reject dtype too wide for bitspersample (#153, breaking).
- Reject big-endian arrays in many codecs.
- Add skipres parameter to jpeg2k_decode (#155).
- Add bitspersample parameter to htj2k_encode (#153).
- Add bitspersample and color transformation parameter to jpegls_encode (#150).
- Add option to write SPIFF header in jpegls_encode (breaking).
- Add perceptualheuristics parameter to jpegxl_encode (#149).
- Add numthreads parameter to zstd_encode and zstd1_encode.
- Add gainmap_gamma, gainmap_level, and multichannel to ultrahdr_encode.
- Add ultrahdr_encode_jpeg and ultrahdr_decode_jpeg functions.
- Add colorinteropid parameter to exr_encode.
- Add compression level parameter to snappy_encode (require Snappy 1.3).
- Add contentsize parameter to lz4f_encode.
- Add chunked decoder to lz4f_decode, used when content size not in header.
- Add ZSTD and LJ2K compression to EXR codec (require OpenEXR 3.5).
- Add colorspace parameter to qoi_encode.
- Add codec parameter to avif_decode.
- Add numthreads parameter to heif_encode and heif_decode.
- Add rgbe_info function, and orientation field to rgbe_header_info C struct.
- Set GIF background alpha to 0 when alpha channel is present (breaking).
- Set JPEG8 lossless data precision to 16 for uint16 by default.
- Set AVIF encoder default speed to match avifenc (breaking).
- Enable writing lossy monochrome AVIF images.
- Update OPENZL codec to FrameInfo API (require OpenZL 0.3.0).
- Support more pixelformats in jpegxr_decode.
- Avoid copy of non-planar input in jpeg2k_encode.
- Avoid extra copy in CZI hilo unpacking.
- Avoid memset on CLEAR in lzw_encode.
- Improve lzw_decode using literal table.
- Improve inner loops in bmp_encode.
- Improve HTJ2K error handling.
- Use uint64 accumulators in imcd_delta, imcd_xor, and imcd_packints_decode.
- Fix issues in static Pyodide builds.

2026.8.16

- Add CHUNKED codec for experimental chunked compression in CZI files.
- Change zarr Byteshuffle, Bitshuffle, Floatpred to ArrayByteCodec (breaking).
- Remove axis parameter from Packbits zarr codecs (breaking).
- Remove height and width parameters from Ccitt zarr codecs (breaking).
- Fix codecs failing on empty or small input (#146, #147).
- Fix zarr codecs squeezing planar dimension (#145).
- Fix sperr_encode fails with non-contiguous input.
- Fix lzw_decode writes to truncated output.
- Fix tiff_decode fails to read 12-bit JPEG compressed TIFF files.
- Fix jpegxl_encode fails to set distance=0 required by libjxl 0.12.
- Add option to specify primaries and transferfunction in (a)png_encode (#142).
- Map htj2k_encode level >= 1.0 to qfactor (breaking; require OpenJPH 0.31).
- Accept float32 input in htj2k_encode (experimental).
- Return HTJ2K images with nonlinear transform as float32 (breaking).
- Improve EXR error handling.
- Update JPEGXS codec to libjxs 3.0.2-ED3.
- Add experimental support for Pyodide (core codecs only).

2026.6.26

- Add B2ND codec based on Blosc2 library.
- Add ISAL codec based on ISA-L library (handles deflate, zlib, and gzip).
- Add OPENZL codec based on OpenZL library (currently Windows and decode only).
- Add block_size, prog_order, and profile parameters to htj2k_encode.
- Add fancyupsampling parameter to jpeg decoder functions.
- Fix tiff_encode modifies input array.
- Avoid unnecessary memory initialization.
- Optimize LZW codec.

2026.6.6

- Limit IntEnum parameters to documented values (breaking).
- Optimize lzw_decode and remove buffersize parameter (breaking).
- Fix floatpred_encode for zero-stride data (#138).
- Add ZSTD1 codec with optional hilo byte shuffle and BGR to RGB conversion.
- Add cms_info function.
- Add spng_encode filter parameter.
- Add Zarr 3 compatible PCX and TGA codecs.
- Support Python 3.15.

2026.5.10

- Add Zarr 3 compatible codecs.
- Add WIC codec based on Windows Imaging Component.
- Add EXR codec based on OpenEXRCore library.
- Add WAVPACK codec based on WavPack library.
- Add HCOMP and PLIO codecs based on modified cfitsio library.
- Add TGA and PCX/DCX legacy codecs.
- Add option to pass SDR image to ultrahdr_encode.
- Add option to specify primaries and transferfunction in jpegxl_encode (#137).
- Add animated WebP encoding and decoding of all frames (breaking).
- Remove cms_encode and cms_decode aliases for cms_transform (breaking).
- Determine colorspace/pixeltype from profiles in cms_transform.
- Allow to pass IntEnum parameters as strings except for levels.
- Support decoding RLE8 and RLE4 compressed BMP.
- Link zopfli_encode level to numiterations parameter.
- Unify image layout handling in encode functions.
- Fix code review issues.
- Drop support for numpy 2.0 (SPEC0), Python 3.11, and macosx_x86_64.

2026.3.6

- Add CCITTRLE, CCITTFAX3 and CCITTFAX4 codecs (decode only).
- Implement packints_encode function.
- Support lerc subcodec in tiff_encode function.
- Support packed integers, ccitt and pixarlog compression in TIFF codec.
- Support bitorder option in PACKINTS codec.
- Support rounding in BFLOAT16 codec.
- Support more BMP types.
- Update PCODEC to new API.
- Fix buffer overflows in third-party code.
- Fix code review issues.

2026.1.14

- Add tiff_encode function.
- Add extra options for HTJ2K (#134).
- Add linear RGB option to cms_profile.
- Change ZSTD default compression level to 3.

2026.1.1

- Enforce positional-only and keyword-only parameters (breaking).
- Base numcodecs.Jpeg on JPEG8 codec (breaking).
- Add HTJ2K codec based on OpenJPH library (#125).
- Add MESHOPT codec based on meshoptimizer library.
- Fix decoding concatenated ZStandard frames.
- Fix potential issues in TIFF and WEBP codecs.
- Fix pyi stub file.
- Change default Brotli compression level to 4.
- Use Brotli streaming API for decoding.
- Enable decoding UltraHDR to uint16.
- Tweak memory allocation and reallocation strategies.
- Use fused types.
- Improve code quality.

2025.11.11

- Fix EER superresolution decoding (breaking; see tifffile #313).
- Add option to eer_decode to add to uint16 array.
- Add option to specify CICP/NCLX parameters in avif_encode (#131).
- Add BFLOAT16 codec.
- Build ABI3 wheels.
- Require Cython >= 3.2.
- Deprecate Python 3.11.

2025.8.2

- Fix szip_encode default output buffer might be too small (#128).
- Fix minor bugs in LZ4H5 codec (#127).
- Avoid grayscale-to-RGB conversions in AVIF codecs.
- Improve AVIF error messages.
- Add flag for free-threading compatibility (#113).
- Do not use zlib uncompress2, which is not available on manylinux.
- Do not build unstable BRUNSLI, PCODEC, SPERR, and SZ3 codecs.
- Require libavif >= 1.3 and Cython >= 3.1.
- Support Python 3.14 and 3.14t.
- Drop support for Python 3.10 and PyPy.

2025.3.30

- Fix some codecs for use with Zarr 3, zarr_format=2 (#123).
- Fix LZ4H5 codec when block size is less than compressed size (#126).
- Fix pglz_compress is not thread-safe.
- Set __module__ attribute on public objects.
- Drop support for Python 3.9, deprecate Python 3.10.

2024.12.30

- Fix out parameter array not zeroed in some cases.
- Fix ultrahdr_encode with linear rgbaf16 input (#108).
- Fix jpegls_encode with level greater than 9 (#119).
- Fix jpeg8_encode with bitspersample and lossless=False (#116).
- Fix excessive buffer allocation in lz4h5_encode (#112).
- Fix build error with libjpeg (#111).

2024.9.22

- Use libjpeg-turbo for all Lossless JPEG bit-depths if possible (#105).
- Fix PackBits encoder fails to skip short replication blocks (#107).
- Fix JPEG2K encoder leaving trailing random bytes (#104).
- Fix encoding and decoding JPEG XL with custom bitspersample (#102).
- Improve error handling in lzf_decode (#103).
- Add Ultra HDR (JPEG_R) codec based on libultrahdr library (#108).
- Add JPEGXS codec based on libjxs library (source only).
- Add SZ3 codec based on SZ3 library.
- Deprecate Python 3.9, support Python 3.13.

2024.6.1

- Fix segfault in sperr_decode.
- Fix segfault when strided-decoding into buffers with unexpected shapes (#98).
- Fix jpeg2k_encoder output buffer too small (#101).
- Add PCODEC codec based on pcodec library.
- Support NumPy 2.

2024.1.1

- Add 8/24-bit BMP codec.
- Add SPERR codec based on SPERR library.
- Add LZO decoder based on lzokay library.
- Add DICOMRLE decoder.
- Enable float16 in CMS codec.
- Enable MCT for lossless JPEG2K encoder (#88).
- Ignore pad-byte in PackBits decoder (#86).
- Fix heif_write_callback error message not set.
- Require lcms2 2.16 with issue-420 fixes.
- Require libjxl 0.9, libaec 1.1, Cython 3.

2023.9.18

- Rebuild with updated dependencies fixes CVE-2024-4863.

2023.9.4

- Map avif_encode level parameter to quality (breaking).
- Support monochrome images in avif_encode.
- Add numthreads parameter to avif_decode (fix imread of AVIF).
- Add quantize filter (BitGroom, BitRound, GBR) via nc4var.c.
- Add LZ4H5 codec.
- Support more BCn compressed DDS fourcc types.
- Require libavif 1.0.

2023.8.12

- Add EER (Electron Event Representation) decoder.
- Add option to pass initial value to crc32 and adler32 checksum functions.
- Add fletcher32 and lookup3 checksum functions via HDF5's h5checksum.c.
- Add Checksum codec for numcodecs.

2023.7.10

- Rebuild with optimized compile flags.

2023.7.4

- Add BCn and DDS decoder via bcdec library.
- Add functions to transcode JPEG XL to/from JPEG (#78).
- Add option to decode select frames from animated WebP.
- Use legacy JPEG8 codec when building without libjpeg-turbo 3 (#65).
- Change blosc2_encode defaults to match blosc2-python (breaking).
- Fix segfault writing JPEG2K with more than 4 samples.
- Fix some codecs returning bytearray by default.
- Fully vendor cfitsio's ricecomp.c.
- Drop support for Python 3.8 and numpy < 1.21 (NEP29).

2023.3.16

- Require libjpeg-turbo 2.1.91 (3.0 beta) and c-blosc2 2.7.1.
- Add experimental type hints.
- Add SZIP codec via libaec library.
- Use Zstd streaming API to decode blocks with unknown decompressed size.
- Remove unused level, index, and numthreads parameters (breaking).
- Make AEC and BLOSC constants enums (breaking).
- Capitalize numcodecs class names (breaking).
- Remove JPEG12 codec (breaking; use JPEG8 instead).
- Encode and decode lossless and 12-bit JPEG with JPEG8 codec by default.
- Remove JPEGSOF3 fallback in JPEG codec.
- Fix slow IFD seeking with libtiff 4.5.
- Fixes for Cython 3.0.

2023.1.23

- Require libjxl 0.8.
- Change mapping of level to distance parameter in jpegxl_encode.
- Add option to specify bitspersample in jpegxl_encode.
- Add option to pass de/linearize tables to LJPEG codec.
- Fix lj92 decoder for SSSS=16 (#59).
- Prefer ljpeg over jpegsof3 codec.
- Add option to specify AVIF encoder codec.
- Support LERC with Zstd or Deflate compression.
- Squeeze chunk arrays by default in numcodecs image compression codecs.

2022.12.24

- Fix PNG codec error handling.
- Fix truncated transferfunctions in cms_profile (#57).
- Fix exceptions not raised in cdef functions not returning Python object.

2022.12.22

- Require libtiff 4.5.
- Require libavif 0.11.
- Change jpegxl_encode level parameter to resemble libjpeg quality (breaking).
- Add LZFSE codec via lzfse library.
- Add LZHAM codec via lzham library.
- Fix AttributeError in cms_profile (#52).
- Support gamma argument in cms_profile (#53).
- Raise limit of TIFF pages to 1048576.
- Use libtiff thread-safe error/warning handlers.
- Add option to specify filters and strategy in png_encode.
- Add option to specify integrity check type in lzma_encode.
- Fix DeprecationWarning with NumPy 1.24.
- Support Python 3.11 and win-arm64.

2022.9.26

- Support JPEG XL multi-channel (planar grayscale only) and multi-frame.
- Require libjxl 0.7.
- Switch to Blosc2 API and require c-blosc 2.4 (breaking).
- Return LogLuv encoded TIFF as float32.
- Add RGBE codec via rgbe.c.

2022.8.8

- Drop support for libjpeg.
- Fix encoding JPEG in RGB color space.
- Require ZFP 1.0.

2022.7.31

- Add option to decode WebP as RGBA.
- Add option to specify WebP compression method.
- Use exact lossless WebP encoding.

2022.7.27

- Add LZW encoder.
- Add QOI codec via qoi.h (#37).
- Add HEIF codec via libheif (source only; #33).
- Add JETRAW codec via Jetraw demo (source only).
- Add ByteShuffle codec, a generic version of FloatPred.
- Replace imcd_floatpred by imcd_byteshuffle (breaking).
- Use bool type in imcd (breaking).

2022.2.22

- Fix jpeg numcodecs with tables (#28).
- Add APNG codec via libpng-apng patch.
- Add lossless and decodingspeed parameters to jpegxl_encode (#30).
- Add option to read JPEG XL animations.
- Add dummy numthreads parameter to codec functions.
- Set default numthreads to 1 (disable multi-threading).
- Drop support for Python 3.7 and numpy < 1.19 (NEP29).

2021.11.20

- Fix testing on pypy and Python 3.10.

2021.11.11

- Require libjxl 0.6.x.
- Add CMS codec via Little CMS library for color space transformations (WIP).
- Add MOZJPEG codec via mozjpeg library (Windows only).
- Add SPNG codec via libspng library.
- Rename avif_encode maxthreads parameter to numthreads (breaking).
- Accept n-dimensional output in non-image numcodecs decoders.
- Support masks in LERC codec.
- Support multi-threading and planar format in JPEG2K codec.
- Support multi-resolution, MCT, bitspersample, and 32-bit in jpeg2k encoder.
- Change jpeg2k_encode level parameter to fixed quality psnr (breaking).
- Change jpegxl_encode effort parameter default to minimum 3.
- Change JPEG encoders to use YCbCr for RGB images by default.
- Replace lerc_encode planarconfig with planar parameter (breaking).
- Add option to specify omp numthreads and chunksize in ZFP codec.
- Set default numthreads to 0.
- Fix Blosc default typesize.
- Fix segfault in jpegxl_encode.
- Replace many constants with enums (breaking).

2021.8.26

- Add BLOSC2 codec via c-blosc2 library.
- Require LERC 3 and libjxl 0.5.
- Do not exceed literal-only size in PackBits encoder.
- Raise ImcdError if output is insufficient in PackBits codecs (breaking).
- Raise ImcdError if input is corrupt in PackBits decoder (breaking).
- Fix delta codec for non-native byteorder.

2021.7.30

- Support more dtypes and axes argument in PackBits encoder.
- Fix worst case output size in PackBits encoder.
- Fix decoding AVIF created with older libavif.
- Fix decoding GIF with disposal to previous for first frame.
- Add lossless option in jpeg_encode.

2021.6.8

- Fix building with Cython 0.3a7.
- Decode TIFF with JPEG compression, YCBCR or CMYK colorspace as RGB24.
- Vendor cfitsio/ricecomp.c for shared library builds on Windows (#18).

2021.5.20

- Add ZLIBNG codec via zlib-ng library.
- Add RCOMP (Rice) codec via cfitsio library.
- Fix decoding of 16-bit JPEG with jpeg_decode.
- Relax user provided output array shape requirement.

2021.4.28

- Change WebP default compression level to lossless.
- Rename jpegxl codec to brunsli (breaking).
- Add new JPEG XL codec via jpeg-xl library.
- Add PGLZ codec via PostgreSQL's pg_lzcompress.c.
- Update to libtiff 4.3 and libjpeg-turbo 2.1.
- Enable JPEG 12-bit codec in manylinux wheels.
- Drop manylinux2010 wheels.

2021.3.31

- Add numcodecs compatible codecs for use by Zarr (experimental).
- Support separate JPEG header in jpeg_decode.
- Do not decode JPEG LS and XL in jpeg_decode (breaking).
- Fix ZFP with partial header.
- Fix JPEG LS tests (#15).
- Fix LZ4F contentchecksum.
- Remove blosc Snappy tests.
- Fix docstrings.

2021.2.26

- Support X2 and X4 floating point predictors (found in DNG).

2021.1.28

- Add option to return JPEG XR fixed point pixel types as integers.
- Add LJPEG codec via liblj92 (alternative to JPEGSOF3 codec).
- Change zopfli header location.

2021.1.11

- Fix build issues (#7, #8).
- Return bytearray instead of bytes on PyPy.
- Raise TypeError if output provided is bytes (breaking).

2021.1.8

- Add float24 codec.
- Update copyrights.

2020.12.24

- Update dependencies and build scripts.

2020.12.22

- Add AVIF codec via libavif.
- Add DEFLATE/Zlib and GZIP codecs via libdeflate.
- Add LZ4F codec.
- Add high compression mode option to lz4_encode.
- Convert JPEG XR 16 and 32-bit fixed point pixel types to float32.
- Fix JPEG 2000 lossy encoding.
- Fix GIF disposal handling.
- Remove support for Python 3.6 (NEP 29).

2020.5.30

- Add LERC codec via ESRI's lerc library.
- Enable building JPEG extensions with libjpeg >= 8.
- Enable distributors to modify build settings.

2020.2.18

- Fix segfault when decoding corrupted LZW segments.
- Work around Cython raises AttributeError when using incompatible numpy.
- Raise ValueError if in-place decoding is not possible (except floatpred).

2020.1.31

- Add GIF codec via giflib.
- Add TIFF decoder via libtiff.
- Add codec_check functions.
- Fix formatting libjpeg error messages.
- Use xfail in tests.
- Load extensions on demand on Python >= 3.7.
- Add build options to skip building specific extensions.
- Split imagecodecs extension into individual extensions.
- Move shared code into shared extension.
- Rename imagecodecs_lite extension and imagecodecs C library to 'imcd'.
- Remove support for Python 2.7 and 3.5.

2019.12.31

- Fix decoding of indexed PNG with transparency.
- Last version to support Python 2.7 and 3.5.

2019.12.16

- Add Zopfli codec.
- Add Snappy codec.
- Rename j2k codec to jpeg2k.
- Rename jxr codec to jpegxr.
- Use Debian's jxrlib.
- Support pathlib and binary streams in imread and imwrite.
- Move external C declarations to pxd files.
- Move shared code to pxi file.
- Update copyright notices.

2019.12.10

- Add version functions.
- Add Brotli codec.
- Add optional JPEG XL codec via Brunsli repacker.

2019.12.3

- Sync with imagecodecs-lite.

2019.11.28

- Add AEC codec via libaec.
- Do not require scikit-image for testing.
- Require CharLS 2.1.

2019.11.18

- Add bitshuffle codec.
- Fix formatting of unknown error numbers.
- Fix test failures with official python-lzf.

2019.11.5

- Rebuild with updated dependencies.

2019.5.22

- Add optional YCbCr chroma subsampling to JPEG encoder.
- Add default reversible mode to ZFP encoder.
- Add imread and imwrite helper functions.

2019.4.20

- Fix setup requirements.

2019.2.22

- Move codecs without 3rd-party C library dependencies to imagecodecs_lite.

2019.2.20

- Rebuild with updated dependencies.

2019.1.20

- Add more pixel formats to JPEG XR codec.
- Add JPEG XR encoder.

2019.1.14

- Add optional ZFP codec via zfp library.
- Add numpy NPY and NPZ codecs.
- Fix some static codechecker errors.

2019.1.1

- Update copyright year.
- Do not install package if Cython extension fails to build.
- Fix compiler warnings.

2018.12.16

- Reallocate LZW buffer on demand.
- Ignore integer type output arguments for codecs returning images.

2018.12.12

- Enable decoding of subsampled J2K images via conversion to RGB.
- Enable decoding of large JPEG using patched libjpeg-turbo.
- Switch to Cython 0.29, language_level=3.

2018.12.1

- Add J2K encoder (WIP).
- Use ZStd content size 1 MB if it cannot be determined.
- Use logging.warning instead of warnings.warn or print.

2018.11.8

- Decode LSB style LZW.
- Fix last byte not written by LZW decoder (bug fix).
- Permit unknown colorspaces in JPEG codecs (e.g. CFA used in TIFF).

2018.10.30

- Add JPEG 8-bit and 12-bit encoders.
- Improve color space handling in JPEG codecs.

2018.10.28

- Rename jpeg0xc3 to jpegsof3.
- Add optional JPEG LS codec via CharLS.
- Fix missing alpha values in jxr_decode.
- Fix decoding JPEG SOF3 with multiple DHTs.

2018.10.22

- Add Blosc codec via libblosc.

2018.10.21

- Builds on Ubuntu 18.04 WSL.
- Include liblzf in srcdist.
- Do not require CreateDecoderFromBytes patch to jxrlib.

2018.10.18

- Improve jpeg_decode wrapper.

2018.10.17

- Add JPEG SOF3 decoder based on jpg_0XC3.cpp.

2018.10.10

- Add PNG codec via libpng.
- Add option to specify output colorspace in JPEG decoder.
- Fix Delta codec for floating point numbers.
- Fix XOR Delta codec.

2018.9.30

- Add LZF codec via liblzf.

2018.9.22

- Add WebP codec via libwebp.

2018.8.29

- Add PackBits encoder.

2018.8.22

- Add link library version information.
- Add option to specify size of LZW buffer.
- Add JPEG 2000 decoder via OpenJPEG.
- Add XOR Delta codec.

2018.8.16

- Link to libjpeg-turbo.
- Support Python 2.7 and Visual Studio 2008.

2018.8.10

- Initial alpha release.
- Add LZW, PackBits, PackInts and FloatPred decoders from tifffile.c module.
- Add JPEG and JPEG XR decoders from czifile.pyx module.
- …
