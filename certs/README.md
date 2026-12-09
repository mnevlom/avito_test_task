# GigaChat trust root

`russian_trusted_root_ca.pem` is the public Russian Trusted Root CA certificate,
exported from the Windows trusted root store in PEM format. It contains no
private key. Its DER fingerprints are:

- SHA-1: `8FF915CCAB7BC16F8C5C8099D53E0E115B3AEC2F`
- SHA-256: `D26D2D0231B7C39F92CC738512BA54103519E4405D68B5BD703E9788CA8ECF31`

Compose mounts it read-only into Gpt2Giga and sets `GIGACHAT_CA_BUNDLE_FILE`.
TLS verification remains enabled. See the [GigaChat certificate instructions](https://developers.sber.ru/docs/ru/gigachat/certificates).
