from .ads import ADSDecoder, ADSEncoder
from .discop import DiscopDecoder, DiscopEncoder
from .simple import HCDecoder, HCEncoder, RandomDecoder, RandomEncoder
from .sparsamp import SparSampDecoder, SparSampEncoder

REGISTRY = {
    "random": (RandomEncoder, RandomDecoder),
    "hc": (HCEncoder, HCDecoder),
    "discop": (DiscopEncoder, DiscopDecoder),
    "discop_base": (DiscopEncoder, DiscopDecoder),
    "sparsamp": (SparSampEncoder, SparSampDecoder),
    "ads": (ADSEncoder, ADSDecoder),
}

DEFAULT_KW = {
    "discop_base": {"recursive": False},
}

# Whether a method is distribution preserving (provably secure given a secure PRNG
# and uniformly random message bits).
PROVABLY_SECURE = {"random": True, "hc": False, "discop": True, "discop_base": True,
                   "sparsamp": True, "ads": True}


def make(method: str, bits: str, seed: int, **kw):
    enc_cls, dec_cls = REGISTRY[method]
    kw = {**DEFAULT_KW.get(method, {}), **kw}
    return enc_cls(bits, seed, **kw), dec_cls(seed, **kw)


def make_decoder(method: str, seed: int, **kw):
    _, dec_cls = REGISTRY[method]
    kw = {**DEFAULT_KW.get(method, {}), **kw}
    return dec_cls(seed, **kw)
