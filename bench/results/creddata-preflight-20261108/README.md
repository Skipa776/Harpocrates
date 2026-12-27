# Historical preflight correction

The model_sha256 value in this older summary hashes a Git LFS pointer, not the ONNX weights. Do not use it as a model fingerprint. The latest preflight is ../creddata-preflight-final-20261108/summary.json, which reports the weights as absent and separates pointer-file and expected-object hashes. No comparative scan ran in either preflight.
