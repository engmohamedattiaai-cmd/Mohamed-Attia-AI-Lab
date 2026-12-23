
import { BrowserProvider, Contract } from "ethers";
import CertificateArtifact from "./contracts/CertificateVerification.json";

export const CONTRACT_ADDRESS =
  "0x061D50C64575BB2f980A8BBdb09210AF9F2cD00a";

export async function connectContract() {
  if (!window.ethereum) {
    throw new Error("Please install MetaMask first.");
  }

  await window.ethereum.request({
    method: "eth_requestAccounts",
  });

  // Ask MetaMask to switch to Ganache Local
  await window.ethereum.request({
    method: "wallet_switchEthereumChain",
    params: [{ chainId: "0x539" }],
  });

  const provider = new BrowserProvider(window.ethereum);

  const network = await provider.getNetwork();

  if (network.chainId !== 1337n) {
    throw new Error(
      `Wrong Network! Current Chain ID: ${network.chainId}. Expected: 1337`
    );
  }

  const signer = await provider.getSigner();

  const contract = new Contract(
    CONTRACT_ADDRESS,
    CertificateArtifact.abi,
    signer
  );

  const address = await signer.getAddress();

  return { provider, signer, contract, address };
}
