# SPVA-Ag public HMAC spectrum-fingerprint reproduction specification r1

## Scope

This specification reproduces the exact-spectrum fingerprint mechanism without
disclosing the production HMAC key or any private record. It defines only the
canonical native wavelength--value payload and its keyed SHA-256 digest.
Sample fingerprints, provider-overlap edges, and the production key are
separate controls.

## Native-pair selection and ordering

1. Apply the registered source-specific unit and target-semantics normalization.
2. Retain only valid finite native wavelength--value pairs.
3. Exclude missing, non-finite, interpolated, and unsupported target cells.
4. Sort the retained pairs by ascending numeric wavelength.
5. Cross-source exact-spectrum identity is permitted only when the separately
   registered target-semantics identifiers agree. That identifier is an
   equality gate and is not included in the HMAC payload.

## Canonical scalar tokens

The implementation applies the following typed tokenization:

| Input type | Canonical token |
|---|---|
| `None` | `null` |
| Boolean true / false | `bool:true` / `bool:false` |
| Finite Python float `x` | `float:` followed by `x.hex()` |
| NaN | `float:nan` |
| Positive / negative infinity | `float:+inf` / `float:-inf` |
| Python integer `n` | `int:` followed by the base-10 value |
| Python datetime, date, or time | Type prefix followed by `isoformat()` |
| Other value `v` | `str:` followed by `str(v)` |

Spectrum payloads use only finite floats after the selection rule above.
Each sorted pair becomes
`[canonical_scalar(float(wavelength)), canonical_scalar(float(value))]`.
The list of pairs is then passed once more through `canonical_scalar`. Because
the payload is a Python list, this produces `str:` followed by Python's string
representation of that list. Encode this complete string as UTF-8.

The digest is:

```text
HMAC-SHA256(key, UTF8(canonical_scalar(sorted_pair_list)))
```

The key must contain at least 32 bytes.

## Synthetic public test key

Use the following 32-byte hexadecimal key only for these public tests:

```text
000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
```

This is a synthetic test key and is unrelated to the production key.

## Test vectors

### Vector 1: one native pair

Input pairs:

```text
[(275.0, 1.0)]
```

Canonical UTF-8 text before HMAC:

```text
str:[['float:0x1.1300000000000p+8', 'float:0x1.0000000000000p+0']]
```

Expected digest:

```text
0d613228d399ed44c190dd258cb16632dc61d3c91b30ecf1857889e1250db6b6
```

### Vector 2: unsorted input

Input pairs:

```text
[(276.0, 2.0), (275.0, 1.0)]
```

Canonical UTF-8 text after ascending wavelength sort:

```text
str:[['float:0x1.1300000000000p+8', 'float:0x1.0000000000000p+0'], ['float:0x1.1400000000000p+8', 'float:0x1.0000000000000p+1']]
```

Expected digest:

```text
03fe0e3d75b9862a08bef6c5ae7746989bf3a1b6995df71eead6ba74e0cd8b82
```

Reversing the two input rows must produce the same digest.

### Vector 3: one changed value

Input pairs:

```text
[(275.0, 1.0), (276.0, 2.5)]
```

Expected digest:

```text
8c7e609a8feb9b4053772646930c4c8c51d07206acf61bddf5630b720e7f2558
```

## Expected exact-spectrum components

For four synthetic records:

- A uses Vector 2 in ascending order;
- B uses Vector 2 in descending input order;
- C uses Vector 3;
- D uses the same native pairs as A but a different target-semantics identifier;

A and B collapse to one exact-spectrum quotient representative. C has a
different digest and remains separate. D has the same digest as A and B but
fails the separate target-semantics equality gate, so it must not be treated as
a cross-source exact-spectrum identity. The expected partition is therefore
`{A,B}`, `{C}`, and `{D}`.

## Security and evidence boundary

The HMAC obscures raw canonical values from ordinary hash comparison but does
not make the private archive publicly distributable. Production keys,
identifiers, exact locations, and private spectra must remain outside public
manifests and logs. The fingerprint controls exact equality only; declared
near-duplicate, provider-overlap, and associated-sample relations are added as
separate graph edges.
