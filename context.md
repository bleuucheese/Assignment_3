Contribution Title
First Author1[0000-1111-2222-3333] and Second Author2[1111-2222-3333-4444]
1 RMIT University, Ho Chi Minh City, Vietnam
2 Springer Heidelberg, Tiergartenstr. 17, 69121 Heidelberg, Germany
 lncs@springer.com
Abstract.
Background:
Objective:
Design:
Results:
Conclusions:
Keywords: ASCON, Hybrid Cryptography Configurations, Post-Quantum Cryptography.
1            Introduction
1.1        Rationale
The transition towards a world with Post-Quantum (PQ) computing is no longer theoretical with the rapid advancements in quantum hardware and the standardization of quantum-safe cryptographic primitives. This shift in the industry is reflected with the standardization of ML-KEM as a post-quantum key establishment mechanism (KEM) in the finalization of FIPS 203 [ref].  Consequently, more cryptographic systems are expected to adopt a quantum-agile design that can withstand both classical and quantum adversaries.
However, there is a critical gap in the lightweight cryptography sector. Standard Post-Quantum Cryptography (PQC) algorithms like ML-KEM-512 pose significant memory, latency, and energy overheads for 8-bit or 32-bit microcontrollers despite their efficiency on desktops [ref]. This limits their practicality for Internet of Things (IoT) and similar environments where resource efficiency is key [ref].
In contrast to this, while Ascon-128a, the winner of the NIST Lightweight Cryptography standardization process, has high efficiency and strong security due to its permutation-based sponge construction [ref], its standard mode is vulnerable to quantum-accelerated algorithms [ref]. This is a result of ASCON’s standard modes relying on symmetric primitives and classical KEMs which leaves them vulnerable to quantum-accelerated attacks when deployed within traditional public key infrastructures [ref].
Recent research has therefore proposed Hybrid cryptographic architectures as a transitional solution by combining post-Quantum KEMs with lightweight Authenticated Encryption with Associated Data (AEAD) scheme [ref]. Despite these proposals, existing literature focuses primarily on individual algorithms performance or isolated hybrid implementations. This highlights a critical gap in the lack of comparative data evaluating how different KEM families, like Lattice-based vs. Code-based, interact with Ascon regarding security properties, resource consumption, and performance. 
This paper addresses the identified research gap by exploring a hybrid transitional solution that combines post-quantum KEMs with Ascon, a lightweight symmetric Data Encryption Mechanism (DEMs). Additionally, it evaluates the feasibility of ASCON’s native post-quantum variant, ASCON-80pq, serving as a viable alternative to the increased complexity introduced by hybrid KEM/DEM architectures.
 
1.2        Objectives
This study conducts a systematic scoping review and comparative analysis of ASCON-based hybrid cryptographic models with Ascon and another Post Quantum Cryptography (PQC) mode, and ASCON’s own Post-Quantum (PQ) to evaluate their suitability for post-quantum deployment in resource limited environments. The objectives of this report are to:
 1.  Compare the performance characteristics of ASCON-128a combined with various KEMs including the lattice-based Kyber-512, the pre-quantum elliptic curve X25519, and the code-based BIKE.
 2.  Quantify the performance and resource overhead, also known as the “Security Tax”, of integrating PQC into lightweight frameworks.
 3.  Assess the viability and trade-offs of Ascon-80pq as a non-hybrid alternative for achieving quantum resistance. 
 4.  Evaluate the statistical randomness and cryptographic entropy of the ciphertexts generated under these hybrid and non-hybrid configurations to assess their security robustness and ensure no degradation occurs during the hybrid encapsulation process.
2            Methods
2.1        Protocol and Registration
This study adopts a PRISMA-SCRA-guided methodology for identifying, selecting, and synthesizing existing research on ASCON-based hybrid post-quantum cryptographic systems. The protocol predefined the research objectives, eligibility criteria, information sources, and data charting strategies prior to the review.
 In addition to the scoping review, controlled experimental benchmarking was conducted for an empirical evaluation of the selected hybrid and non-hybrid ASCON-based cryptographic models under identical conditions. This dual methodology allowed for a qualitative synthesis of prior work and a quantitative assessment of trade-offs between performance and security to strengthen the validity and practical relevance of the findings.
2.2        Information Sources
The literature search was conducted across through Google Scholar, IEEE Xplore, RMIT Library, Science Direct, and SpringerLink. Relevant standards of documentation and technical reports from the National Institute of Standards and Technology (NIST) were also reviewed. The search queries combine keywords like “ASCON”, “PQC”, “post-quantum cryptography”, “hybrid cryptography”, and “IoT security”. Studies were eligible for inclusion if they investigated ASCON or ASCON-based cryptographic constructions and reported measurable performance and security metrics.
2.3        Selection of Sources of Evidence
Records were screened independently by multiple team members, with each reviewer assessing the titles and abstract of approximately 25 sources. Following initial screening, full-text reviews were conducted for shortlisted studies. Source inclusion was determined through group discussion. Once consensus was reached based on alignment with the research question of “Can a hybrid cryptographic architecture can reduce total energy consumption in battery-constrained ECUs compared to a single algorithm approach?”, the source was included in the research.
2.4       Experimental Methodology and Benchmark Design
A controlled experimental analysis was performed to quantitatively compare selected ASCON-based hybrid and non-hybrid cryptographic models to complement the scoping review and address gaps in the sections mentioned above. To ensure reproducibility, fairness, and fine-grained measurement across all configurations, established cryptographic benchmarking practices were followed. The source code used for the experiments is publicly available in the GitHub repository attached with the link in Appendix A. The subsequent sections go over the experiment methodology.
Experimental Environment. A controlled experimental analysis was performed to quantitatively compare selected ASCON-based hybrid and non-hybrid cryptographic models to complement the scoping review and address gaps in the sections mentioned above. To ensure reproducibility, fairness, and fine-grained measurement across all configurations, established cryptographic benchmarking practices were followed. The code used for this experiment can be accessed with this link. The subsequent sections go over the experiment’s methodology.
Cryptographic Models Evaluated. The following four cryptographic models were evaluated:
 1.  Model A: Hybrid ASCON-128a with Kyber-512 (lattice-based PQC KEM).
 2.  Model B: Hybrid ASCNO-128a with BIKE-L1 (code-based PQC KEM).
 3.  Model C: Hybrid ASCON-128a with X25519 (classical elliptic-curve key exchange) as a classical baseline.
 4.  Model D: Standalone ASCON-80pq using a pre-shared symmetric key as a non-hybrid post-quantum alternative.
For the hybrid models, the established shared secret was expanded into a 128-bit data encryption key using HKDF with SHA-256 as per RFC 5869 [ref].
Measurement Methodology. Each of the models were evaluated over 10,100 total iterations in latency test, mea, with the first 100 iterations discarded as warm-up with the command:
   python experiment_final.py –iteration=10000 –ent-payload-mb=5 –seed=1337
A fixed pseudorandom seed (seed=1337) further ensured reproducibility and prevented variance for a consistent test input generation while still preserving cryptographic randomness within the internal operations of each algorithm. Timing measurements were recorded using CPU process time with nanosecond precision to isolate system I/O effects on cryptographic computation. Latency was measured separately for key generation, key encapsulation, key decapsulation, key derivation, encryption, and decryption. Memory consumption was captured via Python’s tracemalloc module and peak allocation was measured exclusively during key establishment.
Evaluation Metrics. Four primary evaluation metrics were measured and analyzed, including:
 1.  Latency (ms): Mean and standard deviation of cryptographic operations 
 2.  Memory Usage (kb): Peak memory allocation during key establishment
 3.  Statistical Randomness: Ciphertext entropy and serial correlation were evaluated using the ENT test to assess the randomness preservation of each cryptographic model
 4.  Bandwidth Overhead: Calculated based on public key and ciphertext sizes for each KEM.
Data Collection & Analysis. Upon completion of the iterations, they were logged to structured CSV files to ensure transparent analysis and independent verification.
3            Results
3.1        Selection of Sources of Evidence
Following the PRISMA-ScR framework, the following sources of evidence were analyzed and compiled:
1.      Primary Experimental Suite: 10,000 iteration per model using nanosecond-precision profiling on a general commodity x86_64 hardware.
2.      Literature Benchmark: A recent study on Kyber-512 + Ascon for IoT to provide a baseline for power consumption and low-power hardware performance [ref]
3.  NIST LWC Finalist Report to provide background information regarding ASCON [ref]
4.  Comparative Performance (Nordic Thingy: 53 study) to offer energy/throughput data for ChaCha20 vs. ASCON [ref]
5.  Hardware Acceleration of Crystals-Kyber (RISC-V study) [ref]
3.2        Critical Appraisal within Individual Sources of evidence
Source 2 reported a ciphertext entropy of 7.91 bits per byte for the Kyber-ASCON hybrid, which is close to the theoretical maximum of 8.0 [ref]. The difference between the entropy values observed in Source 1 (7.9998) and Source 2 is expected due to the hardware constraints, lower iteration counts, and measurement granularity.
Compared to pure Kyber which exhibited CPU a substantially higher power demand (57.4W) and a near-saturation CPU utilization (~99%), the hybrid approach in Source 2 demonstrated a considerably lower computational and energy overhead. This combined with the slightly lower entropy values of pure Kyber (8.0) reflects the trade-off between performance efficiency and cryptographic strength.
 
3.3        Results of Individual Sources of Evidence
Source 1. The statistical analysis of the 10,000-iteration benchmarks (Source 1) is summarized in Table 1.
Table 1. Comparative Performance Benchmarks (Mean Values, N=10000)
Model
Total Latency(ms)
Peak Memory (KB)
Entropy (bits/byte)
Bandwidth (Bytes)
Model A (Kyber-512 + Ascon-128a Hybrid)
~ 132.86
328.19
7.9998
1568
Model B (X25519 + Ascon-128a Hybrid)
~ 130.13
327.02
7.9998
64
Model C (BIKE-L1 + Ascon-128a Hybrid)
~131.79
359.42
7.9998
3114
Ascon-80pq
~ 190.15
300.13
7.9998
16

The hybrid models demonstrate comparable latency profiles, with differences of less than 3ms across post-quantum and classical key exchange variants. X25519 + ASCON-128a achieved the lowest latency and bandwidth overhead, while BIKE-L1 + ASCON exhibited the highest memory and bandwidth consumption.
The ASCON standalone model showed significantly higher total latency despite a lower bandwidth usage. This emphasized the performance cost of repeated symmetric key encryption without hybrid key exchange optimization.
Source 2. The results of the referenced study conducted on IoT environments have been condensed in the table below.
Table 2. Source 2 Results Summarized
Metric
Hybrid Kyber + ASCON
Pure Kyber
Pure ASCON
Encryption Time (ms)
43
135
28
Memory Usage (KB)
2.56
227
1.83
CPU Usage (%)
21.62
99
9.54
Power Consumption (W)
20.76
57.4
10.37
Ciphertext Entropy (bits/byte)
7.91
8.00
3.43

The hybrid design demonstrates significant efficiency gains compared to pure Kyber, particularly in memory usage and power consumption, while still maintaining strong randomness properties lacking in pure ASCON.
Source 3.
3.4        Synthesis of results
A synthesis of the experimental findings of this study revealed a consistent performance hierarchy for hybrid architectures and a Dual-Algorithm Efficiency Threshold. The research question asks if hybrid architecture with ASCON can reduce energy consumption.
Latency and Processing Efficiency. The experimental data (Source 1) indicates that hybrid models like Kyber-512 + Ascon-128a can achieve a mean total latency of approximately 130ms on commodity hardware. This aligns with Source 2, which reports that hybridization outperforms pure post-quantum models (135ms) by delegating the bulk encryption to the lightweight primitives. It is, however, worth noting that hardware acceleration such as the RISC-V extensions as stated in Source 4 can reduce this computational bottleneck by up to 41%.
Memory and Power Tax of Hybrid Architectures. Experimental peak memory allocation for the Kyber-ASCON hybrid was measured at 328.19KB (Source 1). Although this was higher than the optimized 2.56KB reported by Source 2 in IoT environments, hybrid architecture proves to be more efficient than pure Kyber (227KB in Source 2), but less efficient than the ASCON standalone (1.83KB). Energy consumption is also directly proportional to this.
Security and Performance Equilibrium. The results of the 10,000 iterations revealed that the ciphertext entropy remained near perfect at 7.9998 bites/byte (Source 1). This validates the claims in Source 3 that ASCON’s single-core circuit design for AEAD and Hashing delivers solid security without the entropy degradation that is usually associated with lightweight hybrids.
4            Discussion
4.1        Summary of Evidence
The combination of evidence supports a “Conditional Yes” to the research question. If a hybrid cryptographic processes multi-sized frames, a hybrid cryptographic architecture would use less energy overall than single algorithm methods.
 1.  For Small Data: Ascon is the better standalone option because of its low overhead, speed, and security.
 2.  For Large Payloads: The energy efficiency of the quantum resistance of a hybrid key-exchange and the security it offers makes it a viable choice.
4.2        Limitations
The two primary limitations of this study are the use of a high-level language like Python and the usage of general-purpose CPUs which does not account for the instruction set extensions. Although it is appropriate for architectural comparison, the absolute timings would be significantly lower in a lower-level language as in a compiled C implementation. Moreover, the peak memory measurements with tracemalloc also capture Python object overhead which can lead to an overestimated heap requirement of a bare-metal implementation.
Furthermore, the power consumption was estimated via literature synthesis as opposed to direct hardware probing.
4.3        Conclusions
5            Funding 
           Funding- non-sponsored?
 
References


- Violin plot for the entropy
- Faceted bar charts comparing total time (ns) and memory alloc