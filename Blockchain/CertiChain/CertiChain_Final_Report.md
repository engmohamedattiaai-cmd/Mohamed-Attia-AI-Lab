# CertiChain
## Blockchain-Based Academic Certificate Verification Platform

**Final Project Report**

**Course:** Blockchain Computing (SS402)  
**University:** Pharos University in Alexandria  
**Faculty:** Computer Science and Artificial Intelligence  
**Project Title:** CertiChain – Blockchain-Based Academic Certificate Verification Platform  
**Student Name:** Mohamed Attia  
**Submission Date:** December 2026

---

## Abstract

CertiChain is a blockchain-based academic certificate management and verification platform designed to improve the authenticity, integrity, and reliability of academic certificates.

Traditional certificate verification systems may require manual procedures and can be vulnerable to document forgery or unauthorized modifications. CertiChain addresses these challenges by using Blockchain Technology and Smart Contracts to store certificate records securely and provide a transparent verification process.

The system allows an authorized administrator to issue certificates, retrieve certificate details, verify their authenticity, and revoke certificates when necessary. It also uses the SHA-256 cryptographic hashing algorithm to detect modifications in certificate data and generates QR codes to simplify access to certificate information.

The project was developed using Solidity, Ganache, Truffle, React, JavaScript, and Ethers.js. MetaMask is used to connect the application to the local blockchain network.

---

## 1. Introduction

Academic certificates are important documents that prove a student's educational achievements and qualifications. However, traditional certificate systems may face challenges such as document forgery, unauthorized modification, and difficulties in verifying certificate authenticity.

Blockchain Technology provides a decentralized and tamper-resistant approach to storing and managing digital records.

CertiChain applies this technology to academic certificates. Each certificate is registered through a Smart Contract, allowing its information to be retrieved and verified through the blockchain.

The platform provides a simple user interface that connects users to blockchain functionality without requiring direct interaction with Solidity code.

---

## 2. Problem Statement

Traditional academic certificate systems may suffer from several problems:

- Certificate forgery and unauthorized modifications.
- Time-consuming manual verification procedures.
- Difficulty maintaining reliable certificate records.
- Limited transparency in certificate management.
- Challenges in identifying revoked or invalid certificates.

CertiChain aims to reduce these problems by providing blockchain-based certificate registration and verification.

---

## 3. Project Objectives

The main objectives of CertiChain are:

1. Develop a blockchain-based academic certificate management system.
2. Store certificate records using a Solidity Smart Contract.
3. Allow authorized administrators to issue certificates.
4. Enable certificate verification using a unique Certificate ID.
5. Allow administrators to revoke certificates.
6. Apply SHA-256 hashing to verify data integrity.
7. Detect simulated certificate data tampering.
8. Generate QR codes for easier certificate access.
9. Provide a user-friendly dashboard for certificate management.

---

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Solidity | Writing the Smart Contract |
| Ganache | Running a local Ethereum-compatible blockchain |
| Truffle | Compiling, migrating, and managing the Smart Contract |
| React.js | Building the frontend interface |
| JavaScript | Application logic |
| Ethers.js | Connecting React to the blockchain |
| MetaMask | Connecting the user's wallet |
| SHA-256 | Generating and verifying certificate hashes |
| QRCode React | Generating certificate QR codes |
| Node.js and npm | Running the development environment |

---

## 5. System Architecture

CertiChain consists of three main layers:

### 5.1 Frontend Layer

The frontend is developed using React.js. It provides the graphical user interface and allows users to interact with the platform through different pages:

- Dashboard
- Issue Certificate
- Verify Certificate
- Revoke Certificate
- Certificate Details

### 5.2 Blockchain Layer

The blockchain layer uses Ganache as a local development network.

The Solidity Smart Contract stores certificate records and controls the main operations, including issuing, retrieving, verifying, and revoking certificates.

### 5.3 Wallet Integration Layer

MetaMask connects the frontend application to the Ganache network.

Ethers.js is used to communicate with the deployed Smart Contract and execute blockchain operations.

---

## 6. Smart Contract Implementation

The project uses a Solidity Smart Contract named `CertificateVerification`.

The contract contains the following main components:

### 6.1 Certificate Structure

Each certificate contains:

- Certificate ID
- Student Name
- Course Name
- Certificate Hash
- Issue Date
- Revocation Status

### 6.2 Admin Access Control

The Smart Contract defines an administrator address.

The `onlyAdmin` modifier restricts sensitive operations to the authorized administrator.

### 6.3 Issue Certificate

The `issueCertificate()` function creates a new certificate and stores its information on the blockchain.

Each certificate receives a unique sequential ID.

### 6.4 Verify Certificate

The `verifyCertificate()` function checks whether a certificate exists and has not been revoked.

### 6.5 Revoke Certificate

The `revokeCertificate()` function allows the administrator to revoke an existing certificate.

### 6.6 Get Certificate Details

The `getCertificate()` function retrieves the stored certificate information from the blockchain.

---

## 7. SHA-256 Hash Integrity Verification

CertiChain uses the SHA-256 cryptographic hashing algorithm to protect certificate data integrity.

When a certificate is issued, the application generates a hash using the following information:

- Project identifier
- Certificate ID
- Student Name
- Course Name

The generated hash is stored in the Smart Contract.

When certificate details are retrieved, the application recalculates the SHA-256 hash using the retrieved information and compares it with the original hash stored on the blockchain.

If both hashes match, the system displays:

**Integrity Verified – Data is Authentic.**

If the hashes do not match, the system can identify a possible modification in the certificate data.

---

## 8. Tampering Detection

The project includes a Tampering Detection Test to demonstrate how hash verification identifies modified certificate information.

The test allows the user to modify test-only certificate fields without changing the original blockchain record.

The application recalculates the hash of the modified data and compares it with the original blockchain hash.

If the values are different, the system displays:

**TAMPERING DETECTED!**

This demonstrates how cryptographic hashing can help identify unauthorized modifications to certificate information.

The test is a frontend simulation and does not modify the original Smart Contract data.

---

## 9. QR Code Generation

CertiChain includes a QR Code feature for each retrieved certificate.

The QR code contains a URL with the corresponding Certificate ID.

Users can scan the QR code to open the certificate details page in the application.

The application also provides an option to download the QR code as an image.

In the current local development environment, the QR code opens the application through its local development URL.

---

## 10. User Interface and Main Features

### 10.1 Dashboard

The dashboard provides an overview of the certificate management platform.

It displays certificate statistics, including:

- Total Certificates
- Verified Certificates
- Revoked Certificates

### 10.2 Issue Certificate

The administrator can enter the student's name and course name to issue a new certificate.

The application generates the certificate hash and sends the information to the Smart Contract.

### 10.3 Verify Certificate

Users can enter a Certificate ID to retrieve and verify certificate information.

The application checks the certificate status and hash integrity.

### 10.4 Revoke Certificate

The administrator can revoke a certificate when necessary.

A revoked certificate is identified as invalid by the verification function.

### 10.5 Certificate Details

This page displays the certificate information retrieved from the blockchain, including its ID, student name, course name, issue date, stored hash, recalculated hash, and verification status.

It also includes the QR code and Tampering Detection Test.

---

## 11. Testing and Results

The project was tested using the local Ganache blockchain network and MetaMask wallet integration.

The following tests were performed:

| Test Case | Expected Result | Actual Result |
|---|---|---|
| Connect MetaMask | Wallet connects successfully | Passed |
| Connect to Ganache | Correct local network is selected | Passed |
| Issue Certificate | Certificate is stored on blockchain | Passed |
| Retrieve Certificate | Certificate details are displayed | Passed |
| SHA-256 Verification | Original and recalculated hashes match | Passed |
| Authentic Data Test | Authentic data is recognized | Passed |
| Tampering Detection | Modified test data is detected | Passed |
| QR Code Generation | QR code is displayed | Passed |
| Reset Tampering Test | Test fields return to original values | Passed |

### Example of Successful Certificate Verification

The project was tested using Certificate ID 5.

- Student Name: ATTIA
- Course Name: cs ATTIA
- Certificate Status: Active – Verified
- Hash Integrity: Integrity Verified – Data is Authentic

The stored blockchain hash matched the recalculated SHA-256 hash.

### Tampering Test Result

After modifying the test student name from `ATTIA` to `MOHAMED`, the application displayed:

**TAMPERING DETECTED!**

This confirmed that the hash comparison correctly identified the modified test data.

---

## 12. Security Considerations

CertiChain applies several security mechanisms:

1. **Blockchain Storage:** Certificate records are stored through a Smart Contract.
2. **Access Control:** Only the administrator can perform restricted operations such as issuing and revoking certificates.
3. **Cryptographic Hashing:** SHA-256 is used to verify certificate data integrity.
4. **Tampering Detection:** Hash comparison identifies differences between original and modified test data.
5. **Wallet Authentication:** MetaMask is used to connect the application to the blockchain account.

---

## 13. Limitations and Future Work

Although the current implementation demonstrates the main functionality of blockchain-based certificate management, several improvements can be considered for future development:

- Deploying the Smart Contract to a public blockchain network.
- Hosting the frontend application online.
- Enabling public certificate verification without requiring a local development environment.
- Integrating IPFS to store certificate documents in a decentralized manner.
- Adding more advanced administrator and university management roles.
- Improving certificate search and reporting functionality.

---

## 14. Conclusion

CertiChain demonstrates how Blockchain Technology can be used to improve academic certificate management and verification.

The project successfully integrates a Solidity Smart Contract with a React-based frontend application through Ethers.js and MetaMask.

It supports certificate issuance, retrieval, verification, and revocation. Furthermore, SHA-256 hashing provides an additional mechanism for checking certificate data integrity, while the Tampering Detection Test demonstrates how modified data can be identified.

The project highlights the practical application of Blockchain Technology, Smart Contracts, cryptographic hashing, and wallet integration in solving a real-world problem.

**CertiChain provides a practical foundation for a more secure, transparent, and reliable academic certificate verification system.**

---

## References

1. Ethereum Documentation – https://ethereum.org/developers/docs/
2. Solidity Documentation – https://docs.soliditylang.org/
3. Truffle Suite Documentation – https://archive.trufflesuite.com/docs/
4. MetaMask Documentation – https://docs.metamask.io/
5. Ethers.js Documentation – https://docs.ethers.org/
6. React Documentation – https://react.dev/
7. NIST – Secure Hash Standard (FIPS PUB 180-4) – https://csrc.nist.gov/pubs/fips/180-4/upd1/final
