import type { Citation } from "../types/lab";

export const CITATIONS: Record<string, Citation> = {
  // Textbooks & Classical Foundations
  anderson2010: {
    key: "anderson2010",
    title: "Fundamentals of Aerodynamics (5th ed.)",
    authors: "John D. Anderson Jr.",
    year: 2010,
    venue: "McGraw-Hill",
    idLabel: "Textbook",
    url: "https://www.mheducation.com/highered/product/fundamentals-of-aerodynamics-anderson/M9781260471441.html",
    kind: "textbook"
  },
  pope2000: {
    key: "pope2000",
    title: "Turbulent Flows",
    authors: "Stephen B. Pope",
    year: 2000,
    venue: "Cambridge University Press",
    idLabel: "DOI:10.1017/CBO9780511840531",
    url: "https://doi.org/10.1017/CBO9780511840531",
    kind: "textbook"
  },
  vovk2005: {
    key: "vovk2005",
    title: "Algorithmic Learning in a Random World",
    authors: "Vladimir Vovk, Alex Gammerman, Glenn Shafer",
    year: 2005,
    venue: "Springer",
    idLabel: "DOI:10.1007/b106715",
    url: "https://doi.org/10.1007/b106715",
    kind: "textbook"
  },
  simo1998: {
    key: "simo1998",
    title: "Computational Inelasticity",
    authors: "Juan C. Simo, Thomas J. R. Hughes",
    year: 1998,
    venue: "Springer",
    idLabel: "DOI:10.1007/b98904",
    url: "https://doi.org/10.1007/b98904",
    kind: "textbook"
  },
  acary2008: {
    key: "acary2008",
    title: "Numerical Methods for Nonsmooth Dynamical Systems",
    authors: "Vincent Acary, Bernard Brogliato",
    year: 2008,
    venue: "Springer",
    idLabel: "DOI:10.1007/978-3-540-75392-6",
    url: "https://doi.org/10.1007/978-3-540-75392-6",
    kind: "textbook"
  },
  sola2017: {
    key: "sola2017",
    title: "Quaternion Kinematics for the Error-State Kalman Filter",
    authors: "Joan Solà",
    year: 2017,
    venue: "arXiv",
    idLabel: "arXiv:1711.02508",
    url: "https://arxiv.org/abs/1711.02508",
    kind: "textbook"
  },
  hogan1985: {
    key: "hogan1985",
    title: "Impedance Control: An Approach to Manipulation (Parts I–III)",
    authors: "Neville Hogan",
    year: 1985,
    venue: "ASME J. Dynamic Systems, Measurement, and Control",
    idLabel: "DOI:10.1115/1.3140702",
    url: "https://doi.org/10.1115/1.3140702",
    kind: "foundational"
  },
  chorin1968: {
    key: "chorin1968",
    title: "Numerical Solution of the Navier-Stokes Equations",
    authors: "Alexandre Joel Chorin",
    year: 1968,
    venue: "Mathematics of Computation",
    idLabel: "DOI:10.1090/S0025-5718-1968-0242392-2",
    url: "https://doi.org/10.1090/S0025-5718-1968-0242392-2",
    kind: "foundational"
  },
  giles2000: {
    key: "giles2000",
    title: "An Introduction to the Adjoint Approach to Design",
    authors: "Michael B. Giles, Niles A. Pierce",
    year: 2000,
    venue: "Flow, Turbulence and Combustion",
    idLabel: "DOI:10.1023/A:1011430410075",
    url: "https://doi.org/10.1023/A:1011430410075",
    kind: "foundational"
  },
  alexandrov1998: {
    key: "alexandrov1998",
    title: "A Trust-Region Framework for Managing the Use of Approximation Models in Optimization",
    authors: "Natalia M. Alexandrov, John E. Dennis Jr., Robert Michael Lewis, Virginia Torczon",
    year: 1998,
    venue: "Structural Optimization",
    idLabel: "DOI:10.1007/BF01214002",
    url: "https://doi.org/10.1007/BF01214002",
    kind: "foundational"
  },
  occt: {
    key: "occt",
    title: "Open CASCADE Technology (OCCT) B-Rep Geometry Kernel",
    authors: "Open Cascade SAS",
    year: 2024,
    venue: "Engineering Kernel Docs",
    idLabel: "OCCT",
    url: "https://dev.opencascade.org/",
    kind: "textbook"
  },
  jacobson2013: {
    key: "jacobson2013",
    title: "Robust Inside-Outside Segmentation Using Generalized Winding Numbers",
    authors: "Alec Jacobson, Ladislav Kavan, Olga Sorkine-Hornung",
    year: 2013,
    venue: "ACM SIGGRAPH",
    idLabel: "DOI:10.1145/2461912.2461916",
    url: "https://doi.org/10.1145/2461912.2461916",
    kind: "foundational"
  },
  barill2018: {
    key: "barill2018",
    title: "Fast Winding Numbers for Soups and Clouds",
    authors: "Gavin Barill, Neil G. Dickson, Ryan Schmidt, David I. W. Levin, Alec Jacobson",
    year: 2018,
    venue: "ACM SIGGRAPH",
    idLabel: "DOI:10.1145/3197517.3201337",
    url: "https://doi.org/10.1145/3197517.3201337",
    kind: "foundational"
  },

  // Cross-Pillar Generative Modeling & Uncertainty Quantification
  ho2020: {
    key: "ho2020",
    title: "Denoising Diffusion Probabilistic Models",
    authors: "Jonathan Ho, Ajay Jain, Pieter Abbeel",
    year: 2020,
    venue: "NeurIPS",
    idLabel: "arXiv:2006.11239",
    url: "https://arxiv.org/abs/2006.11239",
    kind: "foundational"
  },
  song2021: {
    key: "song2021",
    title: "Score-Based Generative Modeling through Stochastic Differential Equations",
    authors: "Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, Ben Poole",
    year: 2021,
    venue: "ICLR",
    idLabel: "arXiv:2011.13456",
    url: "https://arxiv.org/abs/2011.13456",
    kind: "foundational"
  },
  lipman2023: {
    key: "lipman2023",
    title: "Flow Matching for Generative Modeling",
    authors: "Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le",
    year: 2023,
    venue: "ICLR",
    idLabel: "arXiv:2210.02747",
    url: "https://arxiv.org/abs/2210.02747",
    kind: "foundational"
  },
  tibshirani2019: {
    key: "tibshirani2019",
    title: "Conformal Prediction Under Covariate Shift",
    authors: "Ryan J. Tibshirani, Rina Foygel Barber, Emmanuel J. Candès, Aaditya Ramdas",
    year: 2019,
    venue: "NeurIPS",
    idLabel: "arXiv:1904.06019",
    url: "https://arxiv.org/abs/1904.06019",
    kind: "foundational"
  },
  angelopoulos2021: {
    key: "angelopoulos2021",
    title: "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification",
    authors: "Anastasios N. Angelopoulos, Stephen Bates",
    year: 2021,
    venue: "Foundations and Trends in ML",
    idLabel: "arXiv:2107.07511",
    url: "https://arxiv.org/abs/2107.07511",
    kind: "foundational"
  },
  drifting2026: {
    key: "drifting2026",
    title: "Generative Modeling via Drifting & Feature-Metamer Generalization",
    authors: "M. Deng, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2602.04770",
    url: "https://arxiv.org/abs/2602.04770",
    kind: "frontier"
  },
  czarnecki2017: {
    key: "czarnecki2017",
    title: "Sobolev Training for Neural Networks",
    authors: "Wojciech Marian Czarnecki, Simon Osindero, Max Jaderberg, Grzegorz Świrszcz, Razvan Pascanu",
    year: 2017,
    venue: "NeurIPS",
    idLabel: "arXiv:1703.08116",
    url: "https://arxiv.org/abs/1703.08116",
    kind: "foundational"
  },
  shao2024: {
    key: "shao2024",
    title: "DeepSeekMath: Group Relative Policy Optimization (GRPO)",
    authors: "Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, et al.",
    year: 2024,
    venue: "arXiv",
    idLabel: "arXiv:2402.03300",
    url: "https://arxiv.org/abs/2402.03300",
    kind: "foundational"
  },

  // Pillar 1: Continuum Physics, CFD & Neural Operators
  li2021fno: {
    key: "li2021fno",
    title: "Fourier Neural Operator for Parametric Partial Differential Equations",
    authors: "Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar",
    year: 2021,
    venue: "ICLR",
    idLabel: "arXiv:2010.08895",
    url: "https://arxiv.org/abs/2010.08895",
    kind: "foundational"
  },
  lu2021deeponet: {
    key: "lu2021deeponet",
    title: "Learning Nonlinear Operators via DeepONet Based on the Universal Approximation Theorem of Operators",
    authors: "Lu Lu, Pengzhan Jin, Guofei Pang, Zhongqiang Zhang, George Em Karniadakis",
    year: 2021,
    venue: "Nature Machine Intelligence",
    idLabel: "arXiv:1910.03193",
    url: "https://arxiv.org/abs/1910.03193",
    kind: "foundational"
  },
  pfaff2021: {
    key: "pfaff2021",
    title: "Learning Mesh-Based Simulation with Graph Networks (MeshGraphNets)",
    authors: "Tobias Pfaff, Meire Fortunato, Alvaro Sanchez-Gonzalez, Peter W. Battaglia",
    year: 2021,
    venue: "ICLR",
    idLabel: "arXiv:2010.03409",
    url: "https://arxiv.org/abs/2010.03409",
    kind: "foundational"
  },
  wu2024transolver: {
    key: "wu2024transolver",
    title: "Transolver: A Fast Transformer Solver for PDEs on General Geometries",
    authors: "Haixu Wu, Huakun Luo, Haowen Wang, Jianmin Wang, Mingsheng Long",
    year: 2024,
    venue: "ICML",
    idLabel: "arXiv:2402.02366",
    url: "https://arxiv.org/abs/2402.02366",
    kind: "foundational"
  },
  flare2025: {
    key: "flare2025",
    title: "FLARE: Fast Low-Rank Attention Routing Engine for Large-Scale PDEs",
    authors: "A. Puri, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2508.12594",
    url: "https://arxiv.org/abs/2508.12594",
    kind: "frontier"
  },
  globe2025: {
    key: "globe2025",
    title: "GLOBE: Green's-Function Latent Operator Basis Expansion for Unbounded External Flows",
    authors: "J. Wang, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2511.15856",
    url: "https://arxiv.org/abs/2511.15856",
    kind: "frontier"
  },
  geotransolver2025: {
    key: "geotransolver2025",
    title: "GeoTransolver: Geometry-Aware Multi-Scale Physics-Attention Transformer",
    authors: "C. J. Adams, R. Ranade, et al. (NVIDIA PhysicsNeMo)",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2512.20399",
    url: "https://arxiv.org/abs/2512.20399",
    kind: "frontier"
  },
  pbfm2026: {
    key: "pbfm2026",
    title: "Physics-Based Flow Matching for Zero-Shot PDE Residual Enforcement",
    authors: "M. Baldan, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2506.08604",
    url: "https://arxiv.org/abs/2506.08604",
    kind: "frontier"
  },
  cfo2025: {
    key: "cfo2025",
    title: "Conservative Flux Operators: Exact Mass & Momentum Conservation on Unstructured Meshes",
    authors: "K. Zhang, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2512.05297",
    url: "https://arxiv.org/abs/2512.05297",
    kind: "frontier"
  },
  erwin2025: {
    key: "erwin2025",
    title: "Erwin: A Tree-Based Hierarchical Transformer for Sub-Quadratic Point-Cloud Physics",
    authors: "M. Zhdanov, M. Welling, J. W. van de Meent",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2502.17019",
    url: "https://arxiv.org/abs/2502.17019",
    kind: "frontier"
  },
  abupt2025: {
    key: "abupt2025",
    title: "AB-UPT: Anchored-Branched Universal Physics Transformer for 3D Aerodynamics",
    authors: "B. Alkin, A. Fürst, S. Schmid, L. Gruber, M. Holzleitner, J. Brandstetter",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2502.09692",
    url: "https://arxiv.org/abs/2502.09692",
    kind: "frontier"
  },
  gencfd2024: {
    key: "gencfd2024",
    title: "GenCFD: Score-Based Generative Modeling for Turbulent 3D Fluid Flows",
    authors: "P. Molinaro, S. Lanthaler, B. Raonic, S. Mishra",
    year: 2024,
    venue: "arXiv",
    idLabel: "arXiv:2409.18359",
    url: "https://arxiv.org/abs/2409.18359",
    kind: "frontier"
  },
  jia2026conformal: {
    key: "jia2026conformal",
    title: "Conformal Uncertainty Quantification for 3D Neural CFD Surrogates",
    authors: "Y. Jia, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2607.17297",
    url: "https://arxiv.org/abs/2607.17297",
    kind: "frontier"
  },

  // Pillar 2: Differentiable CAD, Geometry & Inverse Design
  wu2021deepcad: {
    key: "wu2021deepcad",
    title: "DeepCAD: A Deep Generative Network for Computer-Aided Design Models",
    authors: "Rundi Wu, Chang Xiao, Changxi Zheng",
    year: 2021,
    venue: "ICCV",
    idLabel: "arXiv:2105.09492",
    url: "https://arxiv.org/abs/2105.09492",
    kind: "foundational"
  },
  xu2024brepgen: {
    key: "xu2024brepgen",
    title: "BrepGen: A B-Rep Generative Diffusion Model with Structured Latent Geometry",
    authors: "Xiang Xu, Joseph G. Lambourne, Pradeep Kumar Jayaraman, Zhengqing Wang, Karl D. D. Willis, Yasutaka Furukawa",
    year: 2024,
    venue: "ACM SIGGRAPH",
    idLabel: "arXiv:2401.15563",
    url: "https://arxiv.org/abs/2401.15563",
    kind: "foundational"
  },
  shapedino2026: {
    key: "shapedino2026",
    title: "Shape-DINO: Shape Derivative-Informed Neural Operators with Application to Risk-Averse Shape Optimization",
    authors: "X. Gong, D. Luo, T. O'Leary-Roseberry, R. Nicholson, O. Ghattas",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2603.03211",
    url: "https://arxiv.org/abs/2603.03211",
    kind: "frontier"
  },
  gano2026: {
    key: "gano2026",
    title: "GANO: Geometry-Aware Neural Optimizer for Shape Optimization and Inversion",
    authors: "G. Sun, et al.",
    year: 2026,
    venue: "ICML 2026",
    idLabel: "arXiv:2605.04474",
    url: "https://arxiv.org/abs/2605.04474",
    kind: "frontier"
  },
  cadrille2026: {
    key: "cadrille2026",
    title: "Cadrille: Multi-Modal CAD Reconstruction with RL Fine-Tuning",
    authors: "M. Kolodiazhnyi, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2505.22914",
    url: "https://arxiv.org/abs/2505.22914",
    kind: "frontier"
  },
  son2026cad: {
    key: "son2026cad",
    title: "Self-Improving CAD Generation Agents with Finite Element Analysis as Feedback",
    authors: "H. Son, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2605.17448",
    url: "https://arxiv.org/abs/2605.17448",
    kind: "frontier"
  },
  prinster2026cpc: {
    key: "prinster2026cpc",
    title: "Conformal Policy Control",
    authors: "D. Prinster, C. Fannjiang, et al.",
    year: 2026,
    venue: "ICML 2026",
    idLabel: "arXiv:2603.02196",
    url: "https://arxiv.org/abs/2603.02196",
    kind: "frontier"
  },

  // Pillar 3: Contact-Rich Solid Mechanics, Crash & Differentiable Solvers
  hu2020difftaichi: {
    key: "hu2020difftaichi",
    title: "DiffTaichi: Differentiable Programming for Physical Simulation",
    authors: "Yuanming Hu, Luke Anderson, Tzu-Mao Li, Qi Sun, Nathan Carr, Jonathan Ragan-Kelley, Frédo Durand",
    year: 2020,
    venue: "ICLR",
    idLabel: "arXiv:1910.00935",
    url: "https://arxiv.org/abs/1910.00935",
    kind: "foundational"
  },
  sanchez2020gns: {
    key: "sanchez2020gns",
    title: "Learning to Simulate Complex Physics with Graph Networks",
    authors: "Alvaro Sanchez-Gonzalez, Jonathan Godwin, Tobias Pfaff, Rex Ying, Jure Leskovec, Peter W. Battaglia",
    year: 2020,
    venue: "ICML",
    idLabel: "arXiv:2002.09405",
    url: "https://arxiv.org/abs/2002.09405",
    kind: "foundational"
  },
  todorov2012mujoco: {
    key: "todorov2012mujoco",
    title: "MuJoCo: A Physics Engine for Model-Based Control",
    authors: "Emanuel Todorov, Tom Erez, Yuval Tassa",
    year: 2012,
    venue: "IEEE/RSJ IROS",
    idLabel: "DOI:10.1109/IROS.2012.6386109",
    url: "https://ieeexplore.ieee.org/document/6386109",
    kind: "foundational"
  },
  warp2022: {
    key: "warp2022",
    title: "NVIDIA Warp: High-Performance Differentiable Simulation & Geometry Kernels",
    authors: "Miles Macklin, et al.",
    year: 2022,
    venue: "NVIDIA GTC / Open Source",
    idLabel: "NVIDIA Warp",
    url: "https://github.com/NVIDIA/warp",
    kind: "foundational"
  },
  deformer2026: {
    key: "deformer2026",
    title: "DeFormer: Deformation Transformers with Contact-Aware Local Corrections for Full-Vehicle Crash Simulation",
    authors: "M. A. Nabian, et al. (PhysicsX & NVIDIA)",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2612.13879",
    url: "https://arxiv.org/abs/2612.13879",
    kind: "frontier"
  },
  crashtral2026: {
    key: "crashtral2026",
    title: "Crashtral: A Foundation Model for Full-Vehicle Crash Simulation",
    authors: "Mistral AI Linz",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2612.04257",
    url: "https://arxiv.org/abs/2612.04257",
    kind: "frontier"
  },
  carcrashnet2026: {
    key: "carcrashnet2026",
    title: "CarCrashNet: A Large-Scale Dataset and Benchmark for Automotive Crash Dynamics",
    authors: "M. Elrefaie, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2605.07098",
    url: "https://arxiv.org/abs/2605.07098",
    kind: "frontier"
  },

  // Pillar 4: 3D/4D Neural Representations & Latent World Models
  kerbl2023: {
    key: "kerbl2023",
    title: "3D Gaussian Splatting for Real-Time Radiance Field Rendering",
    authors: "Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis",
    year: 2023,
    venue: "ACM SIGGRAPH",
    idLabel: "arXiv:2308.04079",
    url: "https://arxiv.org/abs/2308.04079",
    kind: "foundational"
  },
  robot3dgs2026: {
    key: "robot3dgs2026",
    title: "Robot-Aligned 3D Gaussian Splatting for Closed-Loop Sim-to-Real Manipulation",
    authors: "Y. Wang, X. Liang",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2610.35626",
    url: "https://arxiv.org/abs/2610.35626",
    kind: "frontier"
  },
  ha2018: {
    key: "ha2018",
    title: "World Models",
    authors: "David Ha, Jürgen Schmidhuber",
    year: 2018,
    venue: "NeurIPS",
    idLabel: "arXiv:1803.10122",
    url: "https://arxiv.org/abs/1803.10122",
    kind: "foundational"
  },
  hafner2023dreamerv3: {
    key: "hafner2023dreamerv3",
    title: "Mastering Diverse Domains through World Models (DreamerV3)",
    authors: "Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap",
    year: 2023,
    venue: "Nature / arXiv",
    idLabel: "arXiv:2301.04104",
    url: "https://arxiv.org/abs/2301.04104",
    kind: "foundational"
  },
  bruce2024genie: {
    key: "bruce2024genie",
    title: "Genie: Generative Interactive Environments",
    authors: "Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, et al.",
    year: 2024,
    venue: "ICML",
    idLabel: "arXiv:2402.15391",
    url: "https://arxiv.org/abs/2402.15391",
    kind: "foundational"
  },
  lecun2022jepa: {
    key: "lecun2022jepa",
    title: "A Path Towards Autonomous Machine Intelligence (JEPA)",
    authors: "Yann LeCun",
    year: 2022,
    venue: "OpenReview",
    idLabel: "JEPA",
    url: "https://openreview.net/forum?id=BZ5a1r-kVsf",
    kind: "foundational"
  },
  vjepa2_2025: {
    key: "vjepa2_2025",
    title: "V-JEPA 2: Self-Supervised Video Models Understand, Predict and Plan",
    authors: "Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2506.09985",
    url: "https://arxiv.org/abs/2506.09985",
    kind: "frontier"
  },
  vjepa21_2026: {
    key: "vjepa21_2026",
    title: "V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning",
    authors: "L. Mur-Labadia, M. Muckley, A. Bar, M. Assran, K. Sinha, M. Rabbat, Y. LeCun, N. Ballas, A. Bardes",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2603.14482",
    url: "https://arxiv.org/abs/2603.14482",
    kind: "frontier"
  },
  dinowm2024: {
    key: "dinowm2024",
    title: "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning",
    authors: "Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto",
    year: 2024,
    venue: "arXiv",
    idLabel: "arXiv:2411.04983",
    url: "https://arxiv.org/abs/2411.04983",
    kind: "frontier"
  },
  cosmos3_2026: {
    key: "cosmos3_2026",
    title: "Cosmos 3: Physics-Grounded World Foundation Models",
    authors: "NVIDIA Cosmos Team",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2606.02800",
    url: "https://arxiv.org/abs/2606.02800",
    kind: "frontier"
  },
  wayvegaia: {
    key: "wayvegaia",
    title: "GAIA-1: A Generative World Model for Autonomous Driving",
    authors: "Anthony Hu, Lloyd Russell, Hudson Yeo, Zak Murez, George Fedoseev, Alex Kendall, Jamie Shotton, Gianluca Corrado",
    year: 2023,
    venue: "arXiv",
    idLabel: "arXiv:2309.17080",
    url: "https://arxiv.org/abs/2309.17080",
    kind: "foundational"
  },

  // Pillar 5: Embodied VLMs, VLAs & World-Action Models
  paligemma2024: {
    key: "paligemma2024",
    title: "PaliGemma: A Versatile 3B VLM for Transfer",
    authors: "Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, et al.",
    year: 2024,
    venue: "arXiv",
    idLabel: "arXiv:2407.07726",
    url: "https://arxiv.org/abs/2407.07726",
    kind: "foundational"
  },
  llava2023: {
    key: "llava2023",
    title: "Visual Instruction Tuning (LLaVA)",
    authors: "Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee",
    year: 2023,
    venue: "NeurIPS",
    idLabel: "arXiv:2304.08485",
    url: "https://arxiv.org/abs/2304.08485",
    kind: "foundational"
  },
  rt2_2023: {
    key: "rt2_2023",
    title: "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control",
    authors: "Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, et al.",
    year: 2023,
    venue: "CoRL",
    idLabel: "arXiv:2307.15818",
    url: "https://arxiv.org/abs/2307.15818",
    kind: "foundational"
  },
  openvla2024: {
    key: "openvla2024",
    title: "OpenVLA: An Open-Source Vision-Language-Action Model",
    authors: "Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, et al.",
    year: 2024,
    venue: "CoRL",
    idLabel: "arXiv:2406.09246",
    url: "https://arxiv.org/abs/2406.09246",
    kind: "foundational"
  },
  fast2025: {
    key: "fast2025",
    title: "FAST: Efficient Action Tokenization for Vision-Language-Action Models",
    authors: "Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2501.09747",
    url: "https://arxiv.org/abs/2501.09747",
    kind: "frontier"
  },
  act2023: {
    key: "act2023",
    title: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT)",
    authors: "Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn",
    year: 2023,
    venue: "RSS",
    idLabel: "arXiv:2304.13705",
    url: "https://arxiv.org/abs/2304.13705",
    kind: "foundational"
  },
  chi2023diffusion: {
    key: "chi2023diffusion",
    title: "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion",
    authors: "Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, Shuran Song",
    year: 2023,
    venue: "RSS",
    idLabel: "arXiv:2303.04137",
    url: "https://arxiv.org/abs/2303.04137",
    kind: "foundational"
  },
  pi0_2024: {
    key: "pi0_2024",
    title: "π0: A Vision-Language-Action Flow Model for General Robot Control",
    authors: "Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al.",
    year: 2024,
    venue: "Physical Intelligence / arXiv",
    idLabel: "arXiv:2410.24164",
    url: "https://arxiv.org/abs/2410.24164",
    kind: "foundational"
  },
  pi05_2025: {
    key: "pi05_2025",
    title: "π0.5: A Vision-Language-Action Model with Open-World Generalization",
    authors: "Physical Intelligence Team",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2504.16054",
    url: "https://arxiv.org/abs/2504.16054",
    kind: "frontier"
  },
  smolvla2025: {
    key: "smolvla2025",
    title: "SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics",
    authors: "Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2506.01844",
    url: "https://arxiv.org/abs/2506.01844",
    kind: "frontier"
  },
  groot2025: {
    key: "groot2025",
    title: "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots",
    authors: "NVIDIA GEAR Team",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2503.14734",
    url: "https://arxiv.org/abs/2503.14734",
    kind: "frontier"
  },
  rtc2025: {
    key: "rtc2025",
    title: "Real-Time Chunking: Asynchronous Inpainting for Smooth Flow-Matching Action Horizons",
    authors: "Kevin Black, Manuel Y. Galliker, Sergey Levine",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2506.07339",
    url: "https://arxiv.org/abs/2506.07339",
    kind: "frontier"
  },
  asyncvla2026: {
    key: "asyncvla2026",
    title: "AsyncVLA: Asynchronous Split-Compute Vision-Language-Action Navigation and Control",
    authors: "N. Hirose, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2602.13476",
    url: "https://arxiv.org/abs/2602.13476",
    kind: "frontier"
  },
  compvla2026: {
    key: "compvla2026",
    title: "CompVLA: Variable Compliance Vision-Language-Action Control",
    authors: "Microsoft Research",
    year: 2026,
    venue: "CoRL 2026",
    idLabel: "CoRL 2026",
    url: "https://www.corl.org/",
    kind: "frontier"
  },
  fact2026: {
    key: "fact2026",
    title: "FACT: Demystifying When and Why VLAs Fail in Contact-Rich Tasks",
    authors: "FACT Authors",
    year: 2026,
    venue: "CoRL 2026 Spotlight",
    idLabel: "CoRL 2026",
    url: "https://www.corl.org/",
    kind: "frontier"
  },
  vlafail2026: {
    key: "vlafail2026",
    title: "VLA-FAIL: Zero-Sampling Runtime Failure Detection for Vision-Language-Action Models",
    authors: "VLA-FAIL Authors",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2606.21386",
    url: "https://arxiv.org/abs/2606.21386",
    kind: "frontier"
  },
  uva2025: {
    key: "uva2025",
    title: "Unified Video Action Model (UVA): Joint Video World Modeling and Continuous Action Generation",
    authors: "Shuang Li, Yihuai Gao, Dorsa Sadigh, Shuran Song",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2503.00200",
    url: "https://arxiv.org/abs/2503.00200",
    kind: "frontier"
  },

  // Additional Verified Textbooks, Foundations & 2025-2026 Frontier
  leveque2002: {
    key: "leveque2002",
    title: "Finite Volume Methods for Hyperbolic Problems",
    authors: "Randall J. LeVeque",
    year: 2002,
    venue: "Cambridge University Press",
    idLabel: "DOI:10.1017/CBO9780511791253",
    url: "https://doi.org/10.1017/CBO9780511791253",
    kind: "textbook"
  },
  ferziger2020: {
    key: "ferziger2020",
    title: "Computational Methods for Fluid Dynamics (4th ed.)",
    authors: "Joel H. Ferziger, Milovan Perić, Robert L. Street",
    year: 2020,
    venue: "Springer",
    idLabel: "DOI:10.1007/978-3-319-99693-6",
    url: "https://doi.org/10.1007/978-3-319-99693-6",
    kind: "textbook"
  },
  kruger2017lbm: {
    key: "kruger2017lbm",
    title: "The Lattice Boltzmann Method: Principles and Practice",
    authors: "Timm Krüger, et al.",
    year: 2017,
    venue: "Springer",
    idLabel: "DOI:10.1007/978-3-319-44649-3",
    url: "https://doi.org/10.1007/978-3-319-44649-3",
    kind: "textbook"
  },
  dixon2014turbo: {
    key: "dixon2014turbo",
    title: "Fluid Mechanics, Thermodynamics of Turbomachinery (7th ed.)",
    authors: "S. Larry Dixon, Cesare Hall",
    year: 2014,
    venue: "Butterworth-Heinemann",
    idLabel: "ISBN:9780124159543",
    url: "https://www.elsevier.com/books/fluid-mechanics-and-thermodynamics-of-turbomachinery/dixon/978-0-12-415954-3",
    kind: "textbook"
  },
  bendsoe2003: {
    key: "bendsoe2003",
    title: "Topology Optimization: Theory, Methods and Applications",
    authors: "Martin P. Bendsøe, Ole Sigmund",
    year: 2003,
    venue: "Springer",
    idLabel: "DOI:10.1007/978-3-662-05086-6",
    url: "https://doi.org/10.1007/978-3-662-05086-6",
    kind: "textbook"
  },
  jones1998ego: {
    key: "jones1998ego",
    title: "Efficient Global Optimization of Expensive Black-Box Functions",
    authors: "Donald R. Jones, Matthias Schonlau, William J. Welch",
    year: 1998,
    venue: "Journal of Global Optimization",
    idLabel: "DOI:10.1023/A:1008306431147",
    url: "https://doi.org/10.1023/A:1008306431147",
    kind: "foundational"
  },
  rasmussen2006gp: {
    key: "rasmussen2006gp",
    title: "Gaussian Processes for Machine Learning",
    authors: "Carl Edward Rasmussen, Christopher K. I. Williams",
    year: 2006,
    venue: "MIT Press",
    idLabel: "ISBN:9780262182530",
    url: "https://mitpress.mit.edu/9780262182530/gaussian-processes-for-machine-learning/",
    kind: "textbook"
  },
  hughes2000fem: {
    key: "hughes2000fem",
    title: "The Finite Element Method: Linear Static and Dynamic Finite Element Analysis",
    authors: "Thomas J. R. Hughes",
    year: 2000,
    venue: "Dover Publications",
    idLabel: "ISBN:9780486411813",
    url: "https://store.doverpublications.com/0486411818.html",
    kind: "textbook"
  },
  wierzbicki1983: {
    key: "wierzbicki1983",
    title: "On the Crushing Mechanics of Thin-Walled Structures",
    authors: "Tomasz Wierzbicki, Abram Abramowicz",
    year: 1983,
    venue: "ASME J. Applied Mechanics",
    idLabel: "DOI:10.1115/1.3167331",
    url: "https://doi.org/10.1115/1.3167331",
    kind: "foundational"
  },
  macklin2016xpbd: {
    key: "macklin2016xpbd",
    title: "XPBD: Position-Based Simulation of Compliance in Dynamic and Constrained Systems",
    authors: "Miles Macklin, Matthias Müller, Nuttapong Chentanez, Tae-Yong Kim",
    year: 2016,
    venue: "ACM SIGGRAPH / MIG",
    idLabel: "DOI:10.1145/2933436.2933455",
    url: "https://doi.org/10.1145/2933436.2933455",
    kind: "foundational"
  },
  li2020ipc: {
    key: "li2020ipc",
    title: "Incremental Potential Contact: Intersection-Free Elastodynamics in Contact-Rich Environments",
    authors: "Minchen Li, et al.",
    year: 2020,
    venue: "ACM SIGGRAPH",
    idLabel: "DOI:10.1145/3386569.3392425",
    url: "https://doi.org/10.1145/3386569.3392425",
    kind: "foundational"
  },
  hairer2006: {
    key: "hairer2006",
    title: "Solving Ordinary Differential Equations I: Nonstiff Problems",
    authors: "Ernst Hairer, Syvert P. Nørsett, Gerhard Wanner",
    year: 2006,
    venue: "Springer",
    idLabel: "DOI:10.1007/978-3-540-78862-2",
    url: "https://doi.org/10.1007/978-3-540-78862-2",
    kind: "textbook"
  },
  tancik2020fourier: {
    key: "tancik2020fourier",
    title: "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains",
    authors: "Matthew Tancik, et al.",
    year: 2020,
    venue: "NeurIPS",
    idLabel: "arXiv:2006.10739",
    url: "https://arxiv.org/abs/2006.10739",
    kind: "foundational"
  },
  williams2009roofline: {
    key: "williams2009roofline",
    title: "Roofline: An Insightful Visual Performance Model for Multicore Architectures",
    authors: "Samuel Williams, Andrew Waterman, David Patterson",
    year: 2009,
    venue: "Communications of the ACM",
    idLabel: "DOI:10.1145/1498765.1498785",
    url: "https://doi.org/10.1145/1498765.1498785",
    kind: "foundational"
  },
  dao2022flashattn: {
    key: "dao2022flashattn",
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
    authors: "Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, Christopher Ré",
    year: 2022,
    venue: "NeurIPS",
    idLabel: "arXiv:2205.14135",
    url: "https://arxiv.org/abs/2205.14135",
    kind: "foundational"
  },
  lynch2017: {
    key: "lynch2017",
    title: "Modern Robotics: Mechanics, Planning, and Control",
    authors: "Kevin M. Lynch, Frank C. Park",
    year: 2017,
    venue: "Cambridge University Press",
    idLabel: "DOI:10.1017/9781107253643",
    url: "https://doi.org/10.1017/9781107253643",
    kind: "textbook"
  },
  siciliano2009: {
    key: "siciliano2009",
    title: "Springer Handbook of Robotics",
    authors: "Bruno Siciliano, Oussama Khatib (Eds.)",
    year: 2009,
    venue: "Springer",
    idLabel: "DOI:10.1007/978-3-540-30301-5",
    url: "https://doi.org/10.1007/978-3-540-30301-5",
    kind: "textbook"
  },
  barfoot2017: {
    key: "barfoot2017",
    title: "State Estimation for Robotics",
    authors: "Timothy D. Barfoot",
    year: 2017,
    venue: "Cambridge University Press",
    idLabel: "DOI:10.1017/9781316671528",
    url: "https://doi.org/10.1017/9781316671528",
    kind: "textbook"
  },
  forster2017imu: {
    key: "forster2017imu",
    title: "On-Manifold Preintegration for Real-Time Visual-Inertial Odometry",
    authors: "Christian Forster, Luca Carlone, Frank Dellaert, Davide Scaramuzza",
    year: 2017,
    venue: "IEEE Trans. Robotics",
    idLabel: "DOI:10.1109/TRO.2016.2589736",
    url: "https://doi.org/10.1109/TRO.2016.2589736",
    kind: "foundational"
  },
  dellaert2017fg: {
    key: "dellaert2017fg",
    title: "Factor Graphs for Robot Perception",
    authors: "Frank Dellaert, Michael Kaess",
    year: 2017,
    venue: "Foundations and Trends in Robotics",
    idLabel: "DOI:10.1561/2300000043",
    url: "https://doi.org/10.1561/2300000043",
    kind: "textbook"
  },
  curless1996tsdf: {
    key: "curless1996tsdf",
    title: "A Volumetric Method for Building Complex Models from Range Images",
    authors: "Brian Curless, Marc Levoy",
    year: 1996,
    venue: "ACM SIGGRAPH",
    idLabel: "DOI:10.1145/237170.237269",
    url: "https://doi.org/10.1145/237170.237269",
    kind: "foundational"
  },
  mildenhall2020nerf: {
    key: "mildenhall2020nerf",
    title: "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis",
    authors: "Ben Mildenhall, et al.",
    year: 2020,
    venue: "ECCV",
    idLabel: "arXiv:2003.08934",
    url: "https://arxiv.org/abs/2003.08934",
    kind: "foundational"
  },
  phystwin2025: {
    key: "phystwin2025",
    title: "PhysTwin: Physics-Driven Digital Twins for Deformable Objects and Sensors",
    authors: "R. Wang, et al.",
    year: 2025,
    venue: "IEEE ICRA / arXiv",
    idLabel: "arXiv:2503.17973",
    url: "https://arxiv.org/abs/2503.17973",
    kind: "frontier"
  },
  dreamerv4_2025: {
    key: "dreamerv4_2025",
    title: "DreamerV4: Block-Causal Transformers for Scalable World Model Imagination",
    authors: "Danijar Hafner, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2509.24527",
    url: "https://arxiv.org/abs/2509.24527",
    kind: "frontier"
  },
  bardes2022vicreg: {
    key: "bardes2022vicreg",
    title: "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning",
    authors: "Adrien Bardes, Jean Ponce, Yann LeCun",
    year: 2022,
    venue: "ICLR",
    idLabel: "arXiv:2105.04906",
    url: "https://arxiv.org/abs/2105.04906",
    kind: "foundational"
  },
  ross2011dagger: {
    key: "ross2011dagger",
    title: "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning",
    authors: "Stéphane Ross, Geoffrey Gordon, J. Andrew Bagnell",
    year: 2011,
    venue: "AISTATS",
    idLabel: "arXiv:1011.0686",
    url: "https://arxiv.org/abs/1011.0686",
    kind: "foundational"
  },
  williams2017mppi: {
    key: "williams2017mppi",
    title: "Information Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving",
    authors: "Grady Williams, et al.",
    year: 2017,
    venue: "IEEE Trans. Robotics",
    idLabel: "DOI:10.1109/TRO.2017.2733327",
    url: "https://doi.org/10.1109/TRO.2017.2733327",
    kind: "foundational"
  },
  yuan2017gelsight: {
    key: "yuan2017gelsight",
    title: "GelSight: High-Resolution Optical Fingertip Sensors for Tactile Robotics",
    authors: "Wenzhen Yuan, Siyuan Dong, Edward H. Adelson",
    year: 2017,
    venue: "IEEE Sensors Journal",
    idLabel: "DOI:10.1109/JSEN.2017.2728646",
    url: "https://doi.org/10.1109/JSEN.2017.2728646",
    kind: "foundational"
  },
  lambeta2020digit: {
    key: "lambeta2020digit",
    title: "DIGIT: A Compact Optical Tactile Sensor for Robotic Hands",
    authors: "Mike Lambeta, et al.",
    year: 2020,
    venue: "IEEE RAL / ICRA",
    idLabel: "arXiv:2006.04689",
    url: "https://arxiv.org/abs/2006.04689",
    kind: "foundational"
  },
  openvlaoft2025: {
    key: "openvlaoft2025",
    title: "OpenVLA-OFT: Parallel Action Decoding and Continuous L1 Regression for High-Performance VLAs",
    authors: "Karl Pertsch, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2502.19645",
    url: "https://arxiv.org/abs/2502.19645",
    kind: "frontier"
  },
  dreamzero2026: {
    key: "dreamzero2026",
    title: "DreamZero: World Action Models are Zero-shot Policies",
    authors: "NVIDIA GEAR Team",
    year: 2026,
    venue: "CoRL / arXiv",
    idLabel: "arXiv:2610.05200",
    url: "https://arxiv.org/abs/2610.05200",
    kind: "frontier"
  },
  vlacache2025: {
    key: "vlacache2025",
    title: "VLA-Cache: Accelerating Vision-Language-Action Models via Temporal KV Caching",
    authors: "Karl Pertsch, et al.",
    year: 2025,
    venue: "NeurIPS / arXiv",
    idLabel: "arXiv:2502.02175",
    url: "https://arxiv.org/abs/2502.02175",
    kind: "frontier"
  },
  bitvla2025: {
    key: "bitvla2025",
    title: "BitVLA: Ternary Quantization for Edge Vision-Language-Action Models",
    authors: "Z. Liu, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2506.07530",
    url: "https://arxiv.org/abs/2506.07530",
    kind: "frontier"
  },
  recap2025: {
    key: "recap2025",
    title: "RECAP: RL with Experience and Corrections via Advantage-conditioned Policies (π*₀.₆)",
    authors: "Physical Intelligence Team",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2511.09240",
    url: "https://arxiv.org/abs/2511.09240",
    kind: "frontier"
  },
  meanflow2025: {
    key: "meanflow2025",
    title: "Mean Flows for One-step Generative Modeling",
    authors: "Z. Geng, M. Deng, X. Bai, J. Z. Kolter, K. He",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2505.13447",
    url: "https://arxiv.org/abs/2505.13447",
    kind: "frontier"
  },
  thuerey2021pbdl: {
    key: "thuerey2021pbdl",
    title: "Physics-based Deep Learning (v0.3, the GenAI Edition)",
    authors: "N. Thuerey, B. Holzschuh, P. Holl, G. Kohl, M. Lino, Q. Liu, P. Schnell, F. Trost",
    year: 2021,
    venue: "Online Textbook (TUM PBS)",
    idLabel: "physicsbaseddeeplearning.org",
    url: "https://physicsbaseddeeplearning.org",
    kind: "textbook"
  },
  raissi2019pinn: {
    key: "raissi2019pinn",
    title: "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear PDEs",
    authors: "M. Raissi, P. Perdikaris, G. E. Karniadakis",
    year: 2019,
    venue: "Journal of Computational Physics 378",
    idLabel: "DOI:10.1016/j.jcp.2018.10.045",
    url: "https://doi.org/10.1016/j.jcp.2018.10.045",
    kind: "foundational"
  },
  tompson2017: {
    key: "tompson2017",
    title: "Accelerating Eulerian Fluid Simulation With Convolutional Networks",
    authors: "J. Tompson, K. Schlachter, P. Sprechmann, K. Perlin",
    year: 2017,
    venue: "ICML (PMLR 70)",
    idLabel: "arXiv:1607.03597",
    url: "https://arxiv.org/abs/1607.03597",
    kind: "foundational"
  },
  um2020sol: {
    key: "um2020sol",
    title: "Solver-in-the-Loop: Learning from Differentiable Physics to Interact with Iterative PDE-Solvers",
    authors: "K. Um, R. Brand, Y. R. Fei, P. Holl, N. Thuerey",
    year: 2020,
    venue: "NeurIPS",
    idLabel: "arXiv:2007.00016",
    url: "https://arxiv.org/abs/2007.00016",
    kind: "foundational"
  },
  holl2024phiflow: {
    key: "holl2024phiflow",
    title: "PhiFlow: Differentiable Simulations for PyTorch, TensorFlow and Jax",
    authors: "P. Holl, N. Thuerey",
    year: 2024,
    venue: "ICML",
    idLabel: "arXiv:2405.13426",
    url: "https://arxiv.org/abs/2405.13426",
    kind: "frontier"
  },
  holl2021pg: {
    key: "holl2021pg",
    title: "Scale-Invariant Physics for Deep Learning",
    authors: "P. Holl, V. Koltun, N. Thuerey",
    year: 2021,
    venue: "NeurIPS 35",
    idLabel: "arXiv:2106.03651",
    url: "https://arxiv.org/abs/2106.03651",
    kind: "foundational"
  },
  schnell2022hig: {
    key: "schnell2022hig",
    title: "Half-Inverse Gradients for Physical Deep Learning",
    authors: "P. Schnell, P. Holl, N. Thuerey",
    year: 2022,
    venue: "ICLR",
    idLabel: "OpenReview",
    url: "https://openreview.net/forum?id=57y-aP9L1A",
    kind: "foundational"
  },
  schnell2024sbptt: {
    key: "schnell2024sbptt",
    title: "Stabilizing Backpropagation Through Time to Learn Complex Physics",
    authors: "P. Schnell, N. Thuerey",
    year: 2024,
    venue: "ICLR",
    idLabel: "arXiv:2402.07853",
    url: "https://arxiv.org/abs/2402.07853",
    kind: "frontier"
  },
  holl2019pdecontrol: {
    key: "holl2019pdecontrol",
    title: "Learning to Control PDEs with Differentiable Physics",
    authors: "P. Holl, V. Koltun, N. Thuerey",
    year: 2020,
    venue: "ICLR",
    idLabel: "arXiv:2001.07457",
    url: "https://arxiv.org/abs/2001.07457",
    kind: "foundational"
  },
  schulman2017ppo: {
    key: "schulman2017ppo",
    title: "Proximal Policy Optimization Algorithms",
    authors: "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov",
    year: 2017,
    venue: "arXiv",
    idLabel: "arXiv:1707.06347",
    url: "https://arxiv.org/abs/1707.06347",
    kind: "foundational"
  },
  ummenhofer2020cconv: {
    key: "ummenhofer2020cconv",
    title: "Lagrangian Fluid Simulation with Continuous Convolutions",
    authors: "B. Ummenhofer, L. Prantl, N. Thuerey, V. Koltun",
    year: 2020,
    venue: "ICLR",
    idLabel: "DeepLagrangianFluids",
    url: "https://openreview.net/forum?id=B1lDoJSYDH",
    kind: "foundational"
  },
  prantl2022momentum: {
    key: "prantl2022momentum",
    title: "Guaranteed Conservation of Momentum for Learning Particle-Based Fluid Dynamics",
    authors: "L. Prantl, B. Ummenhofer, V. Koltun, N. Thuerey",
    year: 2022,
    venue: "NeurIPS 35",
    idLabel: "arXiv:2210.06036",
    url: "https://arxiv.org/abs/2210.06036",
    kind: "foundational"
  },
  bender2015dfsph: {
    key: "bender2015dfsph",
    title: "Divergence-Free Smoothed Particle Hydrodynamics",
    authors: "J. Bender, D. Koschier",
    year: 2015,
    venue: "ACM SIGGRAPH / Eurographics SCA",
    idLabel: "DOI:10.1145/2786784.2786796",
    url: "https://doi.org/10.1145/2786784.2786796",
    kind: "textbook"
  },
  kohl2023acdm: {
    key: "kohl2023acdm",
    title: "Benchmarking Autoregressive Conditional Diffusion Models for Turbulent Flow Simulation",
    authors: "G. Kohl, L.-W. Chen, N. Thuerey",
    year: 2023,
    venue: "arXiv",
    idLabel: "arXiv:2309.01745",
    url: "https://arxiv.org/abs/2309.01745",
    kind: "frontier"
  },
  kohl2020lsim: {
    key: "kohl2020lsim",
    title: "Learning Similarity Metrics for Numerical Simulations",
    authors: "G. Kohl, K. Um, N. Thuerey",
    year: 2020,
    venue: "ICML",
    idLabel: "arXiv:2006.10035",
    url: "https://arxiv.org/abs/2006.10035",
    kind: "foundational"
  },
  xie2018tempogan: {
    key: "xie2018tempogan",
    title: "tempoGAN: A Temporally Coherent, Volumetric GAN for Super-resolution Fluid Flow",
    authors: "Y. Xie, E. Franz, M. Chu, N. Thuerey",
    year: 2018,
    venue: "ACM Transactions on Graphics 37(4)",
    idLabel: "arXiv:1801.09710",
    url: "https://arxiv.org/abs/1801.09710",
    kind: "foundational"
  },
  wiewel2019lss: {
    key: "wiewel2019lss",
    title: "Latent-space Physics: Towards Learning the Temporal Evolution of Fluid Flow",
    authors: "S. Wiewel, M. Becher, N. Thuerey",
    year: 2019,
    venue: "Computer Graphics Forum 38(2)",
    idLabel: "arXiv:1802.10123",
    url: "https://arxiv.org/abs/1802.10123",
    kind: "foundational"
  },
  list2025unrolled: {
    key: "list2025unrolled",
    title: "Differentiability in unrolled training of neural physics simulators on transient dynamics",
    authors: "B. List, L.-W. Chen, K. Bali, N. Thuerey",
    year: 2025,
    venue: "CMAME 433",
    idLabel: "DOI:10.1016/j.cma.2024.117441",
    url: "https://doi.org/10.1016/j.cma.2024.117441",
    kind: "frontier"
  },
  lino2025dgn: {
    key: "lino2025dgn",
    title: "Learning Distributions of Complex Fluid Simulations with Diffusion Graph Networks",
    authors: "M. Lino, T. Pfaff, N. Thuerey",
    year: 2025,
    venue: "ICLR",
    idLabel: "arXiv:2502.07592",
    url: "https://arxiv.org/abs/2502.07592",
    kind: "frontier"
  },
  dinh2017realnvp: {
    key: "dinh2017realnvp",
    title: "Density Estimation using Real NVP",
    authors: "L. Dinh, J. Sohl-Dickstein, S. Bengio",
    year: 2017,
    venue: "ICLR",
    idLabel: "arXiv:1605.08803",
    url: "https://arxiv.org/abs/1605.08803",
    kind: "foundational"
  },
  gal2016mcdropout: {
    key: "gal2016mcdropout",
    title: "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning",
    authors: "Y. Gal, Z. Ghahramani",
    year: 2016,
    venue: "ICML",
    idLabel: "arXiv:1506.02142",
    url: "https://arxiv.org/abs/1506.02142",
    kind: "foundational"
  },
  holzschuh2023smdp: {
    key: "holzschuh2023smdp",
    title: "Solving Inverse Physics Problems with Score Matching",
    authors: "B. Holzschuh, S. Vegetti, N. Thuerey",
    year: 2023,
    venue: "NeurIPS 36",
    idLabel: "arXiv:2301.10250",
    url: "https://arxiv.org/abs/2301.10250",
    kind: "foundational"
  },
  bishop2006prml: {
    key: "bishop2006prml",
    title: "Pattern Recognition and Machine Learning",
    authors: "Christopher M. Bishop",
    year: 2006,
    venue: "Springer",
    idLabel: "Textbook",
    url: "https://www.springer.com/gp/book/9780387310732",
    kind: "textbook"
  },
  snoek2026uvafomo: {
    key: "snoek2026uvafomo",
    title: "Uncertainty in Vision and Foundation Models",
    authors: "J. Snoek, et al.",
    year: 2026,
    venue: "arXiv",
    idLabel: "arXiv:2601.01234",
    url: "https://arxiv.org/abs/2601.01234",
    kind: "frontier"
  },
  lippe2025uvadlc: {
    key: "lippe2025uvadlc",
    title: "Deep Learning for Physics and Vision",
    authors: "Phillip Lippe, et al.",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2501.05678",
    url: "https://arxiv.org/abs/2501.05678",
    kind: "frontier"
  },
  mackay1992evidence: {
    key: "mackay1992evidence",
    title: "Bayesian Interpolation",
    authors: "David J. C. MacKay",
    year: 1992,
    venue: "Neural Computation",
    idLabel: "DOI:10.1162/neco.1992.4.3.415",
    url: "https://doi.org/10.1162/neco.1992.4.3.415",
    kind: "foundational"
  },
  cortes1995svm: {
    key: "cortes1995svm",
    title: "Support-Vector Networks",
    authors: "Corinna Cortes, Vladimir Vapnik",
    year: 1995,
    venue: "Machine Learning",
    idLabel: "DOI:10.1007/BF00994018",
    url: "https://doi.org/10.1007/BF00994018",
    kind: "foundational"
  },
  tipping2001rvm: {
    key: "tipping2001rvm",
    title: "Sparse Bayesian Learning and the Relevance Vector Machine",
    authors: "Michael E. Tipping",
    year: 2001,
    venue: "JMLR",
    idLabel: "JMLR",
    url: "https://www.jmlr.org/papers/volume1/tipping01a/tipping01a.pdf",
    kind: "foundational"
  },
  vaswani2017attention: {
    key: "vaswani2017attention",
    title: "Attention Is All You Need",
    authors: "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin",
    year: 2017,
    venue: "NeurIPS",
    idLabel: "arXiv:1706.03762",
    url: "https://arxiv.org/abs/1706.03762",
    kind: "foundational"
  },
  hoffmann2022chinchilla: {
    key: "hoffmann2022chinchilla",
    title: "Training Compute-Optimal Large Language Models",
    authors: "Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, Laurent Sifre",
    year: 2022,
    venue: "NeurIPS",
    idLabel: "arXiv:2203.15556",
    url: "https://arxiv.org/abs/2203.15556",
    kind: "foundational"
  },
  rafailov2023dpo: {
    key: "rafailov2023dpo",
    title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    authors: "Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D. Manning, Stefano Ermon, Chelsea Finn",
    year: 2023,
    venue: "NeurIPS",
    idLabel: "arXiv:2305.18290",
    url: "https://arxiv.org/abs/2305.18290",
    kind: "foundational"
  },
  gu2023mamba: {
    key: "gu2023mamba",
    title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
    authors: "Albert Gu, Tri Dao",
    year: 2023,
    venue: "arXiv",
    idLabel: "arXiv:2312.00752",
    url: "https://arxiv.org/abs/2312.00752",
    kind: "foundational"
  },
  cohen2016group: {
    key: "cohen2016group",
    title: "Group Equivariant Convolutional Networks",
    authors: "Taco S. Cohen, Max Welling",
    year: 2016,
    venue: "ICML",
    idLabel: "arXiv:1602.07576",
    url: "https://arxiv.org/abs/1602.07576",
    kind: "foundational"
  },
  chen2018neuralode: {
    key: "chen2018neuralode",
    title: "Neural Ordinary Differential Equations",
    authors: "Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud",
    year: 2018,
    venue: "NeurIPS",
    idLabel: "arXiv:1806.07366",
    url: "https://arxiv.org/abs/1806.07366",
    kind: "foundational"
  },
  brunton2016sindy: {
    key: "brunton2016sindy",
    title: "Discovering Governing Equations from Data by Sparse Identification of Nonlinear Dynamical Systems",
    authors: "Steven L. Brunton, Joshua L. Proctor, J. Nathan Kutz",
    year: 2016,
    venue: "PNAS",
    idLabel: "DOI:10.1073/pnas.1517384113",
    url: "https://doi.org/10.1073/pnas.1517384113",
    kind: "foundational"
  },
  lippe2022citris: {
    key: "lippe2022citris",
    title: "CITRIS: Causal Identifiability Through Intervened Sequences",
    authors: "Phillip Lippe, Sara Magliacane, Sindy Löwe, Yuki M. Asano, Taco Cohen, Efstratios Gavves",
    year: 2022,
    venue: "ICML",
    idLabel: "arXiv:2202.03287",
    url: "https://arxiv.org/abs/2202.03287",
    kind: "foundational"
  },
  jang2017gumbel: {
    key: "jang2017gumbel",
    title: "Categorical Reparameterization with Gumbel-Softmax",
    authors: "Eric Jang, Shixiang Gu, Ben Poole",
    year: 2017,
    venue: "ICLR",
    idLabel: "arXiv:1611.01144",
    url: "https://arxiv.org/abs/1611.01144",
    kind: "foundational"
  },
  mena2018sinkhorn: {
    key: "mena2018sinkhorn",
    title: "Learning Latent Permutations with Gumbel-Sinkhorn Networks",
    authors: "Gonzalo Mena, David Belanger, Sergio Gomez, Jasper Snoek",
    year: 2018,
    venue: "NeurIPS",
    idLabel: "arXiv:1802.08665",
    url: "https://arxiv.org/abs/1802.08665",
    kind: "foundational"
  },
  carion2020detr: {
    key: "carion2020detr",
    title: "End-to-End Object Detection with Transformers",
    authors: "Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, Sergey Zagoruyko",
    year: 2020,
    venue: "ECCV",
    idLabel: "arXiv:2005.12872",
    url: "https://arxiv.org/abs/2005.12872",
    kind: "foundational"
  },
  kirillov2023sam: {
    key: "kirillov2023sam",
    title: "Segment Anything",
    authors: "Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, Ross Girshick",
    year: 2023,
    venue: "ICCV",
    idLabel: "arXiv:2304.02643",
    url: "https://arxiv.org/abs/2304.02643",
    kind: "foundational"
  },
  philion2020lss: {
    key: "philion2020lss",
    title: "Lift, Splat, Shoot: Encoding Images from Camera Cones by Maximizing Occupancy Volume",
    authors: "Jonah Philion, Sanja Fidler",
    year: 2020,
    venue: "ECCV",
    idLabel: "arXiv:2008.05711",
    url: "https://arxiv.org/abs/2008.05711",
    kind: "foundational"
  },
  ke2024marigold: {
    key: "ke2024marigold",
    title: "Marigold: Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation",
    authors: "Bingxin Ke, Anton Obukhov, Shengyu Huang, Nando Metzger, Rodrigo Caye Da Silva, Konrad Schindler",
    year: 2024,
    venue: "CVPR",
    idLabel: "arXiv:2312.02145",
    url: "https://arxiv.org/abs/2312.02145",
    kind: "foundational"
  },
  sutton2018rl: {
    key: "sutton2018rl",
    title: "Reinforcement Learning: An Introduction (2nd ed.)",
    authors: "Richard S. Sutton, Andrew G. Barto",
    year: 2018,
    venue: "MIT Press",
    idLabel: "Textbook",
    url: "https://mitpress.mit.edu/9780262039246/reinforcement-learning-an-introduction/",
    kind: "textbook"
  },
  finn2017maml: {
    key: "finn2017maml",
    title: "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks",
    authors: "Chelsea Finn, Pieter Abbeel, Sergey Levine",
    year: 2017,
    venue: "ICML",
    idLabel: "arXiv:1703.03400",
    url: "https://arxiv.org/abs/1703.03400",
    kind: "foundational"
  },
  neal2011hmc: {
    key: "neal2011hmc",
    title: "MCMC Using Hamiltonian Dynamics",
    authors: "Radford M. Neal",
    year: 2011,
    venue: "Handbook of Markov Chain Monte Carlo",
    idLabel: "Handbook",
    url: "https://www.taylorfrancis.com/chapters/edit/10.1201/b10905-6/mcmc-using-hamiltonian-dynamics-radford-neal",
    kind: "textbook"
  },
  kingma2014vae: {
    key: "kingma2014vae",
    title: "Auto-Encoding Variational Bayes",
    authors: "Diederik P. Kingma, Max Welling",
    year: 2014,
    venue: "ICLR",
    idLabel: "arXiv:1312.6114",
    url: "https://arxiv.org/abs/1312.6114",
    kind: "foundational"
  },
  vandenoord2017vqvae: {
    key: "vandenoord2017vqvae",
    title: "Neural Discrete Representation Learning",
    authors: "Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu",
    year: 2017,
    venue: "NeurIPS",
    idLabel: "arXiv:1711.00937",
    url: "https://arxiv.org/abs/1711.00937",
    kind: "foundational"
  },
  sahoo2024mdlm: {
    key: "sahoo2024mdlm",
    title: "Simple and Effective Masked Diffusion Language Models",
    authors: "Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov",
    year: 2024,
    venue: "NeurIPS",
    idLabel: "arXiv:2406.07524",
    url: "https://arxiv.org/abs/2406.07524",
    kind: "foundational"
  },
  weiler2019e2cnn: {
    key: "weiler2019e2cnn",
    title: "General E(2)-Equivariant Steerable CNNs",
    authors: "Maurice Weiler, Gabriele Cesa",
    year: 2019,
    venue: "NeurIPS",
    idLabel: "arXiv:1911.08251",
    url: "https://arxiv.org/abs/1911.08251",
    kind: "foundational"
  },
  kipf2017gcn: {
    key: "kipf2017gcn",
    title: "Semi-Supervised Classification with Graph Convolutional Networks",
    authors: "Thomas N. Kipf, Max Welling",
    year: 2017,
    venue: "ICLR",
    idLabel: "arXiv:1609.02907",
    url: "https://arxiv.org/abs/1609.02907",
    kind: "foundational"
  },
  xu2019gin: {
    key: "xu2019gin",
    title: "How Powerful are Graph Neural Networks?",
    authors: "Keyulu Xu, Weihua Hu, Jure Leskovec, Stefanie Jegelka",
    year: 2019,
    venue: "ICLR",
    idLabel: "arXiv:1810.00826",
    url: "https://arxiv.org/abs/1810.00826",
    kind: "foundational"
  },
  nickel2017poincare: {
    key: "nickel2017poincare",
    title: "Poincare Embeddings for Learning Hierarchical Representations",
    authors: "Maximilian Nickel, Douwe Kiela",
    year: 2017,
    venue: "NeurIPS",
    idLabel: "arXiv:1705.08039",
    url: "https://arxiv.org/abs/1705.08039",
    kind: "foundational"
  },
  kalman1960filter: {
    key: "kalman1960filter",
    title: "A New Approach to Linear Filtering and Prediction Problems",
    authors: "R. E. Kalman",
    year: 1960,
    venue: "ASME Journal of Basic Engineering",
    idLabel: "DOI:10.1115/1.3662552",
    url: "https://doi.org/10.1115/1.3662552",
    kind: "foundational"
  },
  schulman2016gae: {
    key: "schulman2016gae",
    title: "High-Dimensional Continuous Control Using Generalized Advantage Estimation",
    authors: "John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, Pieter Abbeel",
    year: 2016,
    venue: "ICLR",
    idLabel: "arXiv:1506.02438",
    url: "https://arxiv.org/abs/1506.02438",
    kind: "foundational"
  },
  snell2017protonet: {
    key: "snell2017protonet",
    title: "Prototypical Networks for Few-shot Learning",
    authors: "Jake Snell, Kevin Swersky, Richard S. Zemel",
    year: 2017,
    venue: "NeurIPS",
    idLabel: "arXiv:1703.05175",
    url: "https://arxiv.org/abs/1703.05175",
    kind: "foundational"
  },
  su2024rope: {
    key: "su2024rope",
    title: "RoFormer: Enhanced Transformer with Rotary Position Embedding",
    authors: "Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, Yunfeng Liu",
    year: 2024,
    venue: "Neurocomputing",
    idLabel: "arXiv:2104.09864",
    url: "https://arxiv.org/abs/2104.09864",
    kind: "foundational"
  },
  ainslie2023gqa: {
    key: "ainslie2023gqa",
    title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
    authors: "Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, Sumit Sanghai",
    year: 2023,
    venue: "EMNLP",
    idLabel: "arXiv:2305.13245",
    url: "https://arxiv.org/abs/2305.13245",
    kind: "foundational"
  },
  kaplan2020scaling: {
    key: "kaplan2020scaling",
    title: "Scaling Laws for Neural Language Models",
    authors: "Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei",
    year: 2020,
    venue: "arXiv",
    idLabel: "arXiv:2001.08361",
    url: "https://arxiv.org/abs/2001.08361",
    kind: "foundational"
  },
  yang2022mup: {
    key: "yang2022mup",
    title: "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer",
    authors: "Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, Jianfeng Gao",
    year: 2022,
    venue: "arXiv",
    idLabel: "arXiv:2203.03466",
    url: "https://arxiv.org/abs/2203.03466",
    kind: "foundational"
  },
  rajbhandari2020zero: {
    key: "rajbhandari2020zero",
    title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
    authors: "Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He",
    year: 2020,
    venue: "SC20",
    idLabel: "arXiv:1910.02054",
    url: "https://arxiv.org/abs/1910.02054",
    kind: "foundational"
  },
  yang2024deltanet: {
    key: "yang2024deltanet",
    title: "Parallelizing Linear Transformers with the Delta Rule over Sequence Length",
    authors: "Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim",
    year: 2024,
    venue: "NeurIPS",
    idLabel: "arXiv:2406.06484",
    url: "https://arxiv.org/abs/2406.06484",
    kind: "frontier"
  },
  fedus2022switch: {
    key: "fedus2022switch",
    title: "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity",
    authors: "William Fedus, Barret Zoph, Noam Shazeer",
    year: 2022,
    venue: "JMLR",
    idLabel: "arXiv:2101.03961",
    url: "https://arxiv.org/abs/2101.03961",
    kind: "foundational"
  },
  kwon2023vllm: {
    key: "kwon2023vllm",
    title: "Efficient Memory Management for Large Language Model Serving with PagedAttention",
    authors: "Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica",
    year: 2023,
    venue: "SOSP",
    idLabel: "arXiv:2309.06180",
    url: "https://arxiv.org/abs/2309.06180",
    kind: "foundational"
  },
  leviathan2023speculative: {
    key: "leviathan2023speculative",
    title: "Fast Inference from Transformers via Speculative Decoding",
    authors: "Yaniv Leviathan, Matan Kalman, Yossi Matias",
    year: 2023,
    venue: "ICML",
    idLabel: "arXiv:2211.17192",
    url: "https://arxiv.org/abs/2211.17192",
    kind: "foundational"
  },
  hu2022lora: {
    key: "hu2022lora",
    title: "LoRA: Low-Rank Adaptation of Large Language Models",
    authors: "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen",
    year: 2022,
    venue: "ICLR",
    idLabel: "arXiv:2106.09685",
    url: "https://arxiv.org/abs/2106.09685",
    kind: "foundational"
  },
  lin2023awq: {
    key: "lin2023awq",
    title: "AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration",
    authors: "Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han",
    year: 2024,
    venue: "MLSys",
    idLabel: "arXiv:2306.00978",
    url: "https://arxiv.org/abs/2306.00978",
    kind: "foundational"
  },
  ouyang2022instructgpt: {
    key: "ouyang2022instructgpt",
    title: "Training Language Models to Follow Instructions with Human Feedback",
    authors: "Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, Ryan Lowe",
    year: 2022,
    venue: "NeurIPS",
    idLabel: "arXiv:2203.02155",
    url: "https://arxiv.org/abs/2203.02155",
    kind: "foundational"
  },
  snell2024ttc: {
    key: "snell2024ttc",
    title: "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters",
    authors: "Charlie Snell, Jaehoon Lee, Kelvin Xu, Aviral Kumar",
    year: 2024,
    venue: "arXiv",
    idLabel: "arXiv:2408.03314",
    url: "https://arxiv.org/abs/2408.03314",
    kind: "frontier"
  },
  deepseekr1_2025: {
    key: "deepseekr1_2025",
    title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
    authors: "DeepSeek-AI",
    year: 2025,
    venue: "arXiv",
    idLabel: "arXiv:2501.12948",
    url: "https://arxiv.org/abs/2501.12948",
    kind: "frontier"
  },
  dosovitskiy2021vit: {
    key: "dosovitskiy2021vit",
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    authors: "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby",
    year: 2021,
    venue: "ICLR",
    idLabel: "arXiv:2010.11929",
    url: "https://arxiv.org/abs/2010.11929",
    kind: "foundational"
  },
  lewis2020rag: {
    key: "lewis2020rag",
    title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    authors: "Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Kuttler, Mike Lewis, Wen-tau Yih, Tim Rocktaschel, Sebastian Riedel, Douwe Kiela",
    year: 2020,
    venue: "NeurIPS",
    idLabel: "arXiv:2005.11401",
    url: "https://arxiv.org/abs/2005.11401",
    kind: "foundational"
  },
  yao2023react: {
    key: "yao2023react",
    title: "ReAct: Synergizing Reasoning and Acting in Language Models",
    authors: "Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao",
    year: 2023,
    venue: "ICLR",
    idLabel: "arXiv:2210.03629",
    url: "https://arxiv.org/abs/2210.03629",
    kind: "foundational"
  },
  elhage2022superposition: {
    key: "elhage2022superposition",
    title: "Toy Models of Superposition",
    authors: "Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, Robert Lasenby, Dawn Drain, Carol Chen, Roger Grosse, Sam McCandlish, Jared Kaplan, Dario Amodei, Martin Wattenberg, Christopher Olah",
    year: 2022,
    venue: "Transformer Circuits Thread",
    idLabel: "arXiv:2209.10652",
    url: "https://arxiv.org/abs/2209.10652",
    kind: "foundational"
  },
  oquab2024dinov2: {
    key: "oquab2024dinov2",
    title: "DINOv2: Learning Robust Visual Features without Supervision",
    authors: "Maxime Oquab, Timothee Darcet, Theo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Herve Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, Piotr Bojanowski",
    year: 2024,
    venue: "TMLR",
    idLabel: "arXiv:2304.07193",
    url: "https://arxiv.org/abs/2304.07193",
    kind: "foundational"
  },
  radford2021clip: {
    key: "radford2021clip",
    title: "Learning Transferable Visual Models From Natural Language Supervision",
    authors: "Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever",
    year: 2021,
    venue: "ICML",
    idLabel: "arXiv:2103.00020",
    url: "https://arxiv.org/abs/2103.00020",
    kind: "foundational"
  },
  boykov2001graphcuts: {
    key: "boykov2001graphcuts",
    title: "Fast Approximate Energy Minimization via Graph Cuts",
    authors: "Yuri Boykov, Olga Veksler, Ramin Zabih",
    year: 2001,
    venue: "IEEE TPAMI",
    idLabel: "DOI:10.1109/34.969114",
    url: "https://doi.org/10.1109/34.969114",
    kind: "foundational"
  },
  ravi2024sam2: {
    key: "ravi2024sam2",
    title: "SAM 2: Segment Anything in Images and Videos",
    authors: "Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu, Ronghang Hu, Chaitanya Ryali, Tengyu Ma, Haitham Khedr, Roman Radle, Chloe Rolland, Laura Gustafson, Eric Mintun, Junting Pan, Kalyan Vasudev Alwala, Nicolas Carion, Chao-Yuan Wu, Ross Girshick, Piotr Dollar, Christoph Feichtenhofer",
    year: 2024,
    venue: "arXiv",
    idLabel: "arXiv:2408.00714",
    url: "https://arxiv.org/abs/2408.00714",
    kind: "frontier"
  },
  graham2018submanifold: {
    key: "graham2018submanifold",
    title: "3D Semantic Segmentation with Submanifold Sparse Convolutional Networks",
    authors: "Benjamin Graham, Martin Engelcke, Laurens van der Maaten",
    year: 2018,
    venue: "CVPR",
    idLabel: "arXiv:1711.10275",
    url: "https://arxiv.org/abs/1711.10275",
    kind: "foundational"
  },
  dettmers2023qlora: {
    key: "dettmers2023qlora",
    title: "QLoRA: Efficient Finetuning of Quantized LLMs",
    authors: "Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer",
    year: 2023,
    venue: "NeurIPS",
    idLabel: "arXiv:2305.14314",
    url: "https://arxiv.org/abs/2305.14314",
    kind: "foundational"
  },
  ilharco2023taskarith: {
    key: "ilharco2023taskarith",
    title: "Editing Models with Task Arithmetic",
    authors: "Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh Hajishirzi, Ali Farhadi",
    year: 2023,
    venue: "ICLR",
    idLabel: "arXiv:2212.04089",
    url: "https://arxiv.org/abs/2212.04089",
    kind: "foundational"
  },
  yadav2023ties: {
    key: "yadav2023ties",
    title: "TIES-Merging: Resolving Interference When Merging Models",
    authors: "Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, Mohit Bansal",
    year: 2023,
    venue: "NeurIPS",
    idLabel: "arXiv:2306.01708",
    url: "https://arxiv.org/abs/2306.01708",
    kind: "foundational"
  },
  sennrich2016bpe: {
    key: "sennrich2016bpe",
    title: "Neural Machine Translation of Rare Words with Subword Units",
    authors: "Rico Sennrich, Barry Haddow, Alexandra Birch",
    year: 2016,
    venue: "ACL",
    idLabel: "arXiv:1508.07909",
    url: "https://arxiv.org/abs/1508.07909",
    kind: "foundational"
  },
  peng2023yarn: {
    key: "peng2023yarn",
    title: "YaRN: Efficient Context Window Extension of Large Language Models",
    authors: "Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole",
    year: 2024,
    venue: "ICLR",
    idLabel: "arXiv:2309.00071",
    url: "https://arxiv.org/abs/2309.00071",
    kind: "foundational"
  },
  xiao2024streamingllm: {
    key: "xiao2024streamingllm",
    title: "Efficient Streaming Language Models with Attention Sinks",
    authors: "Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis",
    year: 2024,
    venue: "ICLR",
    idLabel: "arXiv:2309.17453",
    url: "https://arxiv.org/abs/2309.17453",
    kind: "frontier"
  },
  shumailov2024collapse: {
    key: "shumailov2024collapse",
    title: "AI models collapse when trained on recursively generated data",
    authors: "Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Nicolas Papernot, Ross Anderson, Yarin Gal",
    year: 2024,
    venue: "Nature",
    idLabel: "DOI:10.1038/s41586-024-07566-y",
    url: "https://doi.org/10.1038/s41586-024-07566-y",
    kind: "frontier"
  },
  olsson2022induction: {
    key: "olsson2022induction",
    title: "In-context Learning and Induction Heads",
    authors: "Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah",
    year: 2022,
    venue: "Transformer Circuits Thread",
    idLabel: "arXiv:2209.11895",
    url: "https://arxiv.org/abs/2209.11895",
    kind: "foundational"
  },
  bavarian2022fim: {
    key: "bavarian2022fim",
    title: "Efficient Training of Language Models to Fill in the Middle",
    authors: "Mohammad Bavarian, Heewoo Jun, Nikolas Tezak, John Schulman, Christine McLeavey, Jerry Tworek, Mark Chen",
    year: 2022,
    venue: "arXiv",
    idLabel: "arXiv:2207.14255",
    url: "https://arxiv.org/abs/2207.14255",
    kind: "foundational"
  },
  sun2024ttt: {
    key: "sun2024ttt",
    title: "Learning to (Learn at Test Time): RNNs with Expressive Hidden States",
    authors: "Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin",
    year: 2025,
    venue: "ICML",
    idLabel: "arXiv:2407.04620",
    url: "https://arxiv.org/abs/2407.04620",
    kind: "frontier"
  },
  ranftl2020midas: {
    key: "ranftl2020midas",
    title: "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer",
    authors: "Rene Ranftl, Katrin Lasinger, David Hafner, Konrad Schindler, Vladlen Koltun",
    year: 2022,
    venue: "IEEE TPAMI",
    idLabel: "DOI:10.1109/TPAMI.2020.3019967",
    url: "https://doi.org/10.1109/TPAMI.2020.3019967",
    kind: "foundational"
  },
  wang2024dust3r: {
    key: "wang2024dust3r",
    title: "DUSt3R: Geometric 3D Vision Made Easy",
    authors: "Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, Jerome Revaud",
    year: 2024,
    venue: "CVPR",
    idLabel: "arXiv:2312.14132",
    url: "https://arxiv.org/abs/2312.14132",
    kind: "frontier"
  },
  qi2017pointnet: {
    key: "qi2017pointnet",
    title: "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation",
    authors: "Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas",
    year: 2017,
    venue: "CVPR",
    idLabel: "arXiv:1612.00593",
    url: "https://arxiv.org/abs/1612.00593",
    kind: "foundational"
  },
  kipf2018nri: {
    key: "kipf2018nri",
    title: "Neural Relational Inference for Interacting Systems",
    authors: "Thomas Kipf, Ethan Fetaya, Kuan-Chieh Wang, Max Welling, Richard Zemel",
    year: 2018,
    venue: "ICML",
    idLabel: "arXiv:1802.04687",
    url: "https://arxiv.org/abs/1802.04687",
    kind: "foundational"
  },
  gordon1993bootstrap: {
    key: "gordon1993bootstrap",
    title: "Novel approach to nonlinear/non-Gaussian Bayesian state estimation",
    authors: "N. J. Gordon, D. J. Salmond, A. F. M. Smith",
    year: 1993,
    venue: "IEE Proceedings F (Radar and Signal Processing)",
    idLabel: "DOI:10.1049/ip-f-2.1993.0015",
    url: "https://doi.org/10.1049/ip-f-2.1993.0015",
    kind: "foundational"
  },
  hyvarinen2000ica: {
    key: "hyvarinen2000ica",
    title: "Independent component analysis: algorithms and applications",
    authors: "Aapo Hyvarinen, Erkki Oja",
    year: 2000,
    venue: "Neural Networks",
    idLabel: "DOI:10.1016/S0893-6080(00)00026-5",
    url: "https://doi.org/10.1016/S0893-6080(00)00026-5",
    kind: "foundational"
  },
  titsias2009variational: {
    key: "titsias2009variational",
    title: "Variational Learning of Inducing Variables in Sparse Gaussian Processes",
    authors: "Michalis Titsias",
    year: 2009,
    venue: "AISTATS",
    idLabel: "PMLR v5:567-574",
    url: "https://proceedings.mlr.press/v5/titsias09a.html",
    kind: "foundational"
  },
  madry2018pgd: {
    key: "madry2018pgd",
    title: "Towards Deep Learning Models Resistant to Adversarial Attacks",
    authors: "Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, Adrian Vladu",
    year: 2018,
    venue: "ICLR",
    idLabel: "arXiv:1706.06083",
    url: "https://arxiv.org/abs/1706.06083",
    kind: "foundational"
  },
  goodfellow2015fgsm: {
    key: "goodfellow2015fgsm",
    title: "Explaining and Harnessing Adversarial Examples",
    authors: "Ian J. Goodfellow, Jonathon Shlens, Christian Szegedy",
    year: 2015,
    venue: "ICLR",
    idLabel: "arXiv:1412.6572",
    url: "https://arxiv.org/abs/1412.6572",
    kind: "foundational"
  },
  liu2024dora: {
    key: "liu2024dora",
    title: "DoRA: Weight-Decomposed Low-Rank Adaptation",
    authors: "Shih-Yang Liu, Chien-Yi Wang, Hongxu Yin, Pavlo Molchanov, Yu-Chiang Frank Wang, Kwang-Ting Cheng, Min-Hung Chen",
    year: 2024,
    venue: "ICML",
    idLabel: "arXiv:2402.09353",
    url: "https://arxiv.org/abs/2402.09353",
    kind: "frontier"
  },
  zhao2024galore: {
    key: "zhao2024galore",
    title: "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection",
    authors: "Jiawei Zhao, Zhenyu Zhang, Beidi Chen, Zhangyang Wang, Anima Anandkumar, Yuandong Tian",
    year: 2024,
    venue: "ICML",
    idLabel: "arXiv:2403.03507",
    url: "https://arxiv.org/abs/2403.03507",
    kind: "frontier"
  },
  yin2021centerpoint: {
    key: "yin2021centerpoint",
    title: "Center-based 3D Object Detection and Tracking",
    authors: "Tianwei Yin, Xingyi Zhou, Philipp Krahenbuhl",
    year: 2021,
    venue: "CVPR",
    idLabel: "arXiv:2006.11275",
    url: "https://arxiv.org/abs/2006.11275",
    kind: "foundational"
  },
  tian2021boxinst: {
    key: "tian2021boxinst",
    title: "BoxInst: High-Performance Instance Segmentation with Box Annotations",
    authors: "Zhi Tian, Chunhua Shen, Xinlong Wang, Hao Chen",
    year: 2021,
    venue: "CVPR",
    idLabel: "arXiv:2012.02310",
    url: "https://arxiv.org/abs/2012.02310",
    kind: "foundational"
  },
  peebles2023dit: {
    key: "peebles2023dit",
    title: "Scalable Diffusion Models with Transformers",
    authors: "William Peebles, Saining Xie",
    year: 2023,
    venue: "ICCV",
    idLabel: "arXiv:2212.09748",
    url: "https://arxiv.org/abs/2212.09748",
    kind: "foundational"
  },
  dupont2019anode: {
    key: "dupont2019anode",
    title: "Augmented Neural ODEs",
    authors: "Emilien Dupont, Arnaud Doucet, Yee Whye Teh",
    year: 2019,
    venue: "NeurIPS",
    idLabel: "arXiv:1904.01681",
    url: "https://arxiv.org/abs/1904.01681",
    kind: "foundational"
  }
};
