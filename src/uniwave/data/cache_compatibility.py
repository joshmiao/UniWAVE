"""Fail closed for historical implementation-compatibility receipts."""
import os

def admit_cache_implementation(*args, **kwargs):
    if any(os.environ.get(k) for k in ('UNIWAVE_CACHE_COMPATIBILITY_RECEIPT', 'UNIWAVE_CACHE_COMPATIBILITY_RECEIPT_SHA256')):
        raise ValueError('Historical compatibility receipts are unsupported; regenerate caches with this release')
    return False
