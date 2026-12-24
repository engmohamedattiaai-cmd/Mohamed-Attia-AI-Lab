
@'
# 🔗 CertiChain
### Blockchain-Based Academic Certificate Verification System

CertiChain is a decentralized academic certificate management and verification platform built using Blockchain Technology. It enables authorized institutions to issue, verify, and revoke academic certificates securely and transparently.

The system uses Ethereum Smart Contracts to store certificate records and SHA-256 hashing to verify data integrity and detect unauthorized modifications.

---

## 🚀 Key Features

- **Certificate Issuance:** Issue academic certificates and store their records on the blockchain.
- **Certificate Verification:** Verify certificate authenticity using its unique ID.
- **Certificate Revocation:** Revoke certificates when necessary.
- **QR Code Verification:** Generate QR codes for certificates and access their verification details.
- **SHA-256 Hashing:** Generate digital fingerprints for certificate data.
- **Hash Integrity Verification:** Compare certificate hashes to detect unauthorized changes.
- **Tampering Simulation:** Simulate certificate modification and demonstrate tampering detection.
- **Interactive Dashboard:** Display certificate statistics, including total, verified, and revoked certificates.
- **MetaMask Integration:** Connect a wallet to interact with the blockchain.
- **Smart Contract Security:** Manage certificate records through Solidity smart contracts.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Solidity | Smart Contract Development |
| Ethereum | Blockchain Network |
| Truffle | Smart Contract Compilation and Deployment |
| Ganache | Local Blockchain Development |
| React.js | Frontend Development |
| Vite | Frontend Development Server |
| Ethers.js | Blockchain Interaction |
| MetaMask | Wallet Integration |
| Crypto-JS | SHA-256 Hashing |
| qrcode.react | QR Code Generation |
| JavaScript | Application Logic |
| CSS | User Interface Styling |

---

## 🏗️ System Architecture

The platform consists of three main layers:

1. **Frontend Layer:** React-based interface for managing and verifying certificates.
2. **Blockchain Layer:** Solidity Smart Contract deployed on an Ethereum-compatible network.
3. **Integrity Layer:** SHA-256 hashing mechanism used to detect changes in certificate data.

### Certificate Verification Workflow

1. An authorized institution issues a certificate.
2. The Smart Contract stores the certificate information and its hash.
3. The system retrieves certificate information when verification is requested.
4. The application calculates the hash of the current certificate data.
5. The calculated hash is compared with the stored blockchain hash.
6. The application displays the verification result.

---

## 🔐 Hash Integrity & Tampering Detection

CertiChain uses SHA-256 to generate a unique digital fingerprint for certificate data.

- **Integrity Verified:** The calculated hash matches the stored hash.
- **Tampering Detected:** The calculated hash does not match the stored hash.

The Tampering Simulation feature demonstrates how unauthorized changes can be detected without modifying the original blockchain record.

---

## ⚙️ Installation & Setup

### Prerequisites

Make sure you have installed:

- Node.js
- npm
- Git
- Ganache
- MetaMask
- Truffle

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/CertiChain.git
cd CertiChain
```

### 2. Install Project Dependencies

```bash
npm install
```

### 3. Start Ganache

Launch Ganache and configure the local blockchain network.

Example configuration:

- RPC URL: `http://127.0.0.1:8545`
- Chain ID: `1337`

### 4. Compile Smart Contracts

```bash
npx truffle compile
```

### 5. Deploy Smart Contracts

```bash
npx truffle migrate --reset
```

Make sure the deployed contract address and ABI are correctly configured in the frontend.

### 6. Install Frontend Dependencies

```bash
cd frontend
npm install
```

### 7. Start the Frontend

```bash
npm run dev
```

Open the local URL displayed by Vite in your browser.

---

## 🦊 MetaMask Configuration

Connect MetaMask to your local Ganache network.

Example settings:

- Network Name: Ganache Local
- RPC URL: `http://127.0.0.1:8545`
- Chain ID: `1337`
- Currency Symbol: ETH

Use a local Ganache development account for testing.

**Never publish private keys or Secret Recovery Phrases.**

---

## 📂 Project Structure

```text
CertiChain/
│
├── contracts/
│   └── CertificateVerification.sol
│
├── migrations/
│
├── test/
│
├── frontend/
│   ├── src/
│   │   ├── contracts/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── contract.js
│   ├── package.json
│   └── index.html
│
├── truffle-config.js
├── package.json
├── .gitignore
└── README.md
```

---

## 🎯 Project Objectives

- Improve academic certificate security.
- Reduce certificate forgery.
- Provide transparent and reliable verification.
- Protect certificate data integrity.
- Demonstrate practical applications of Blockchain Technology.

---

## 🔮 Future Improvements

- Role-Based Access Control for educational institutions.
- IPFS integration for decentralized certificate document storage.
- Public certificate verification portal.
- Enhanced institutional authentication.
- Multi-institution support.
- Automated certificate verification services.

---

## 👨‍💻 Author

**Mohamed Attia**

GitHub: [@engmohamedattiaai-cmd](https://github.com/engmohamedattiaai-cmd)

Frontend: [Open CertiChain](http://localhost:5173/)

## 📜 License

This project is developed for educational and academic purposes.
'@ | Set-Content -Path README.md -Encoding UTF8
