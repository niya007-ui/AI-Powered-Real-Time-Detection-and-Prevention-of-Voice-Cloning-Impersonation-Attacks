import os
import datetime
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization

def create_self_signed_cert():
    # Ensure the certs folder exists
    os.makedirs("certs", exist_ok=True)
    cert_path = "certs/cert.pem"
    key_path = "certs/key.pem"

    print("[*] Generating local self-signed SSL certificates for LAN HTTPS...")
    
    # Generate a private key
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    
    # Define the certificate subject and issuer (localhost)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
    ])

    # Build the certificate
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .sign(key, hashes.SHA256())
    )

    # Write the key file
    with open(key_path, "wb") as f:
        f.write(key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption()
        ))

    # Write the cert file
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    print(f"[+] SSL certificates successfully generated: {cert_path} and {key_path}")
    return cert_path, key_path

if __name__ == "__main__":
    create_self_signed_cert()