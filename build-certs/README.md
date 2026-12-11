Optional. If your network inspects TLS (pip fails with CERTIFICATE_VERIFY_FAILED during
`docker build`), copy your organisation's proxy CA certificate here as a `.crt` or `.pem` file.
It is used only to install Python packages in a build stage that is thrown away; it is not
in the final image. Certificates in this folder are ignored by git.
