import React from "react";

export interface LabPreviewSvgProps {
  previewKind: string;
  accent?: string;
}

export const LabPreviewSvg: React.FC<LabPreviewSvgProps> = ({
  previewKind,
  accent = "#2a78d6"
}) => {
  const k = previewKind.toLowerCase();

  const renderArtwork = () => {
    if (k === "kl-bayes") {
      return (
        <g>
          <path d="M 16 58 Q 42 16, 68 58" fill="none" stroke="#94a3b8" strokeWidth="1.3" />
          <path d="M 44 58 Q 72 20, 100 58" fill="none" stroke={accent} strokeWidth="1.8" />
          <path d="M 44 58 Q 72 20, 100 58 L 100 64 L 44 64 Z" fill={`${accent}25`} />
          <line x1="16" y1="64" x2="124" y2="64" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
        </g>
      );
    }
    if (k === "gaussian-schur") {
      return (
        <g>
          <rect x="20" y="20" width="40" height="40" rx="4" fill={`${accent}20`} stroke={accent} strokeWidth="1.4" />
          <rect x="68" y="20" width="36" height="40" rx="4" fill="var(--soft, #f1f5f9)" stroke="#94a3b8" strokeWidth="1.2" />
          <rect x="20" y="68" width="40" height="24" rx="4" fill="var(--soft, #f1f5f9)" stroke="#94a3b8" strokeWidth="1.2" />
          <rect x="68" y="68" width="36" height="24" rx="4" fill="#eb683425" stroke="#eb6834" strokeWidth="1.4" />
        </g>
      );
    }
    if (k === "laplace-evidence") {
      return (
        <g>
          <path d="M 20 60 Q 72 10, 124 60" fill="none" stroke={accent} strokeWidth="2" />
          <path d="M 52 60 Q 72 32, 92 60" fill="none" stroke="#eb6834" strokeWidth="1.6" strokeDasharray="2 2" />
          <line x1="72" y1="20" x2="72" y2="60" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" strokeDasharray="3 2" />
          <line x1="16" y1="60" x2="128" y2="60" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
        </g>
      );
    }
    if (k === "kernel-gp") {
      return (
        <g>
          <path d="M 16 42 Q 42 16, 72 42 T 128 42" fill="none" stroke={accent} strokeWidth="2" />
          <path d="M 16 28 Q 42 4, 72 28 T 128 28 L 128 56 Q 72 70, 16 56 Z" fill={`${accent}15`} />
          {[24, 54, 88, 112].map((x, i) => (
            <circle key={i} cx={x} cy={i % 2 === 0 ? 35 : 49} r="3" fill="var(--ink, #0f172a)" />
          ))}
        </g>
      );
    }
    if (k === "factor-graph") {
      return (
        <g>
          <circle cx="32" cy="36" r="8" fill="var(--soft, #f1f5f9)" stroke={accent} strokeWidth="1.6" />
          <rect x="60" y="28" width="16" height="16" rx="2" fill={accent} />
          <circle cx="104" cy="36" r="8" fill="var(--soft, #f1f5f9)" stroke={accent} strokeWidth="1.6" />
          <line x1="40" y1="36" x2="60" y2="36" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <line x1="76" y1="36" x2="96" y2="36" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
        </g>
      );
    }
    if (k === "variational-em") {
      return (
        <g>
          <circle cx="44" cy="42" r="18" fill={`${accent}20`} stroke={accent} strokeWidth="1.6" />
          <circle cx="92" cy="42" r="18" fill="#eb683420" stroke="#eb6834" strokeWidth="1.6" />
          <path d="M 58 34 C 68 24, 78 24, 88 34" fill="none" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <path d="M 88 50 C 78 60, 68 60, 58 50" fill="none" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
        </g>
      );
    }
    if (k === "bnn-mdn") {
      return (
        <g>
          <line x1="24" y1="24" x2="72" y2="42" stroke="#94a3b8" strokeWidth="1.2" />
          <line x1="24" y1="60" x2="72" y2="42" stroke="#94a3b8" strokeWidth="1.2" />
          <path d="M 92 20 Q 110 32, 92 44 Q 110 56, 92 68" fill="none" stroke={accent} strokeWidth="1.8" />
          <circle cx="24" cy="24" r="4" fill={accent} />
          <circle cx="24" cy="60" r="4" fill={accent} />
          <circle cx="72" cy="42" r="5" fill="#eb6834" />
        </g>
      );
    }
    if (k === "contrastive-pgd") {
      return (
        <g>
          <rect x="24" y="20" width="80" height="44" rx="4" fill="var(--soft, #f8fafc)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <circle cx="64" cy="42" r="14" fill={`${accent}25`} stroke={accent} strokeWidth="1.6" />
          <path d="M 54 42 L 78 32 L 74 52 Z" fill="#eb6834" />
        </g>
      );
    }
    if (k === "hmc-ebm") {
      return (
        <g>
          <ellipse cx="72" cy="42" rx="44" ry="22" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.2" />
          <path d="M 32 52 C 48 20, 96 20, 112 52" fill="none" stroke={accent} strokeWidth="2" />
          <circle cx="72" cy="34" r="3.5" fill="#eb6834" />
          <path d="M 72 34 Q 84 42, 96 38" fill="none" stroke="#1baf7a" strokeWidth="1.5" />
        </g>
      );
    }
    if (k === "vae-flow") {
      return (
        <g>
          <rect x="16" y="28" width="20" height="28" rx="3" fill="var(--soft, #f1f5f9)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <rect x="58" y="34" width="20" height="16" rx="3" fill={`${accent}30`} stroke={accent} strokeWidth="1.6" />
          <rect x="100" y="28" width="20" height="28" rx="3" fill="var(--soft, #f1f5f9)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <line x1="36" y1="42" x2="58" y2="42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <line x1="78" y1="42" x2="100" y2="42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" strokeDasharray="2 2" />
        </g>
      );
    }
    if (k === "score-dit") {
      return (
        <g>
          {[0, 1, 2].map((r) =>
            [0, 1, 2].map((c) => (
              <rect
                key={`${r}-${c}`}
                x={26 + c * 28}
                y={16 + r * 18}
                width="22"
                height="14"
                rx="3"
                fill={r === 1 && c === 1 ? accent : "var(--soft, #f1f5f9)"}
                stroke="var(--preview-stroke, #334155)"
                strokeWidth="1.2"
              />
            ))
          )}
        </g>
      );
    }
    if (k === "gumbel-sinkhorn") {
      return (
        <g>
          {[20, 42, 64].map((y, i) => (
            <line key={i} x1="24" y1={y} x2="120" y2={y} stroke="var(--line, #e2e8f0)" strokeWidth="1.2" />
          ))}
          <circle cx="40" cy="20" r="4" fill={accent} />
          <circle cx="80" cy="42" r="4" fill={accent} />
          <circle cx="100" cy="64" r="4" fill={accent} />
          <line x1="40" y1="20" x2="80" y2="42" stroke="#eb6834" strokeWidth="1.4" />
          <line x1="80" y1="42" x2="100" y2="64" stroke="#eb6834" strokeWidth="1.4" />
        </g>
      );
    }
    if (k === "group-steerable") {
      return (
        <g>
          <circle cx="72" cy="42" r="26" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.2" strokeDasharray="3 2" />
          <path d="M 72 16 L 86 52 L 58 52 Z" fill={`${accent}25`} stroke={accent} strokeWidth="1.6" />
          <circle cx="72" cy="42" r="4" fill="#eb6834" />
        </g>
      );
    }
    if (k === "hyperbolic-poincare") {
      return (
        <g>
          <circle cx="72" cy="42" r="28" fill="var(--soft, #f8fafc)" stroke="var(--ink, #0f172a)" strokeWidth="1.6" />
          <path d="M 44 42 Q 72 20, 100 42" fill="none" stroke={accent} strokeWidth="1.5" />
          <path d="M 44 42 Q 72 64, 100 42" fill="none" stroke={accent} strokeWidth="1.5" />
          <circle cx="72" cy="42" r="3" fill="#eb6834" />
        </g>
      );
    }
    if (k === "neural-ode-sindy") {
      return (
        <g>
          <path d="M 20 60 Q 50 16, 80 40 T 124 24" fill="none" stroke={accent} strokeWidth="2" />
          {[32, 64, 96].map((x, i) => (
            <line key={i} x1={x} y1="18" x2={x} y2="66" stroke="#94a3b8" strokeWidth="1" strokeDasharray="2 2" />
          ))}
          <circle cx="80" cy="40" r="3.5" fill="#eb6834" />
        </g>
      );
    }
    if (k === "causal-dag") {
      return (
        <g>
          <circle cx="32" cy="42" r="10" fill="var(--soft, #f1f5f9)" stroke={accent} strokeWidth="1.5" />
          <circle cx="112" cy="24" r="10" fill="var(--soft, #f1f5f9)" stroke={accent} strokeWidth="1.5" />
          <circle cx="112" cy="60" r="10" fill="var(--soft, #f1f5f9)" stroke={accent} strokeWidth="1.5" />
          <line x1="42" y1="38" x2="102" y2="28" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <line x1="42" y1="46" x2="102" y2="56" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
        </g>
      );
    }
    if (k === "hmm-kalman") {
      return (
        <g>
          {[32, 72, 112].map((x, i) => (
            <g key={i}>
              <circle cx={x} cy="26" r="8" fill={`${accent}25`} stroke={accent} strokeWidth="1.4" />
              <circle cx={x} cy="58" r="8" fill="var(--soft, #f1f5f9)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
              <line x1={x} y1="34" x2={x} y2="50" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
            </g>
          ))}
          <line x1="40" y1="26" x2="64" y2="26" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <line x1="80" y1="26" x2="104" y2="26" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
        </g>
      );
    }
    if (k === "mdp-bellman") {
      return (
        <g>
          {[24, 72, 120].map((x, i) => (
            <rect key={i} x={x - 12} y="30" width="24" height="24" rx="4" fill="var(--soft, #f1f5f9)" stroke={accent} strokeWidth="1.4" />
          ))}
          <path d="M 36 42 L 60 42" stroke="#eb6834" strokeWidth="1.6" />
          <path d="M 84 42 L 108 42" stroke="#eb6834" strokeWidth="1.6" />
        </g>
      );
    }
    if (k === "transformer-rope") {
      return (
        <g>
          <circle cx="72" cy="42" r="24" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.4" />
          <line x1="72" y1="42" x2="94" y2="26" stroke={accent} strokeWidth="2" />
          <line x1="72" y1="42" x2="50" y2="60" stroke="#eb6834" strokeWidth="1.6" />
          <circle cx="72" cy="42" r="3" fill="var(--ink, #0f172a)" />
        </g>
      );
    }
    if (k === "scaling-chinchilla") {
      return (
        <g>
          <path d="M 20 66 L 20 18 M 20 66 L 128 66" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <path d="M 26 24 Q 60 42, 122 60" fill="none" stroke={accent} strokeWidth="2.2" />
          <circle cx="72" cy="42" r="4" fill="#eb6834" />
        </g>
      );
    }
    if (k === "parallel-mesh") {
      return (
        <g>
          {[0, 1].map((r) =>
            [0, 1, 2].map((c) => (
              <rect
                key={`${r}-${c}`}
                x={28 + c * 32}
                y={22 + r * 26}
                width="26"
                height="20"
                rx="3"
                fill={`${accent}20`}
                stroke={accent}
                strokeWidth="1.4"
              />
            ))
          )}
        </g>
      );
    }
    if (k === "ssm-mamba") {
      return (
        <g>
          <path d="M 16 42 Q 44 20, 72 42 T 128 42" fill="none" stroke={accent} strokeWidth="2" />
          <rect x="60" y="30" width="24" height="24" rx="4" fill="#eb683425" stroke="#eb6834" strokeWidth="1.4" />
        </g>
      );
    }
    if (k === "moe-router") {
      return (
        <g>
          <circle cx="32" cy="42" r="8" fill={accent} />
          {[22, 42, 62].map((y, i) => (
            <rect key={i} x="88" y={y} width="24" height="14" rx="3" fill="var(--soft, #f1f5f9)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
          ))}
          <line x1="40" y1="42" x2="88" y2="28" stroke="#eb6834" strokeWidth="1.4" />
          <line x1="40" y1="42" x2="88" y2="48" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
        </g>
      );
    }
    if (k === "dpo-alignment") {
      return (
        <g>
          <path d="M 16 60 Q 64 60, 124 20" fill="none" stroke={accent} strokeWidth="2" />
          <line x1="64" y1="16" x2="64" y2="68" stroke="#94a3b8" strokeWidth="1.2" strokeDasharray="3 2" />
          <circle cx="84" cy="34" r="4" fill="#eb6834" />
        </g>
      );
    }
    if (k === "meta-maml") {
      return (
        <g>
          <ellipse cx="44" cy="48" rx="20" ry="12" fill="none" stroke="#94a3b8" strokeWidth="1.2" />
          <ellipse cx="100" cy="26" rx="20" ry="11" fill="none" stroke="#94a3b8" strokeWidth="1.2" />
          <ellipse cx="98" cy="58" rx="18" ry="10" fill="none" stroke="#94a3b8" strokeWidth="1.2" />
          <circle cx="72" cy="42" r="4.5" fill="#eb6834" />
          <path d="M 72 42 L 46 48 M 72 42 L 98 28 M 72 42 L 96 57" stroke={accent} strokeWidth="1.8" />
          <circle cx="46" cy="48" r="2.5" fill={accent} />
          <circle cx="98" cy="28" r="2.5" fill={accent} />
          <circle cx="96" cy="57" r="2.5" fill={accent} />
        </g>
      );
    }
    if (k === "paged-serving") {
      return (
        <g>
          {[0, 1, 2, 3].map((i) => (
            <rect key={i} x={18 + i * 26} y="20" width="20" height="16" rx="3" fill={i === 2 ? "var(--soft, #f1f5f9)" : `${accent}30`} stroke={accent} strokeWidth="1.3" />
          ))}
          {[0, 1, 2].map((i) => (
            <rect key={i} x={32 + i * 28} y="48" width="22" height="16" rx="3" fill={i === 1 ? "#eb683430" : "#1baf7a25"} stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          ))}
          <path d="M 28 36 L 43 48 M 54 36 L 71 48 M 106 36 L 99 48" stroke="#64748b" strokeWidth="1.2" strokeDasharray="2 2" />
        </g>
      );
    }
    if (k === "rlvr-tree") {
      return (
        <g>
          <circle cx="72" cy="18" r="5" fill="var(--ink, #0f172a)" />
          <line x1="72" y1="23" x2="40" y2="42" stroke="#94a3b8" strokeWidth="1.4" />
          <line x1="72" y1="23" x2="104" y2="42" stroke={accent} strokeWidth="1.8" />
          <circle cx="40" cy="42" r="4.5" fill="#94a3b8" />
          <circle cx="104" cy="42" r="4.5" fill={accent} />
          <line x1="104" y1="46" x2="88" y2="66" stroke="#94a3b8" strokeWidth="1.3" strokeDasharray="2 2" />
          <line x1="104" y1="46" x2="120" y2="66" stroke="#1baf7a" strokeWidth="2" />
          <circle cx="88" cy="66" r="4" fill="var(--preview-line-strong, #cbd5e1)" />
          <circle cx="120" cy="66" r="4.5" fill="#1baf7a" />
        </g>
      );
    }
    if (k === "sae-superposition") {
      return (
        <g>
          <circle cx="44" cy="42" r="20" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.2" />
          {[0, 1, 2, 3, 4].map((i) => {
            const a = (i * 2 * Math.PI) / 5 - Math.PI / 2;
            return (
              <line key={i} x1="44" y1="42" x2={44 + 18 * Math.cos(a)} y2={42 + 18 * Math.sin(a)} stroke={i === 0 ? "#eb6834" : accent} strokeWidth="1.6" />
            );
          })}
          <path d="M 70 42 L 84 42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.5" />
          {[22, 32, 42, 52, 62].map((y, i) => (
            <rect key={i} x="92" y={y - 3} width={i === 1 ? 26 : 8} height="6" rx="2" fill={i === 1 ? "#1baf7a" : "var(--preview-line-strong, #cbd5e1)"} />
          ))}
        </g>
      );
    }
    if (k === "detr-bev") {
      return (
        <g>
          <rect x="24" y="22" width="92" height="40" rx="4" fill="var(--soft, #f8fafc)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <rect x="36" y="30" width="24" height="24" rx="3" fill={`${accent}25`} stroke={accent} strokeWidth="1.5" />
          <rect x="76" y="34" width="20" height="20" rx="3" fill="#eb683425" stroke="#eb6834" strokeWidth="1.5" />
        </g>
      );
    }
    if (k === "potts-sam") {
      return (
        <g>
          {[0, 1, 2, 3, 4].map((r) =>
            [0, 1, 2, 3, 4].map((c) => {
              const obj = r >= 1 && r <= 3 && c >= 1 && c <= 3 && !(r === 3 && c === 3);
              return (
                <rect
                  key={`${r}-${c}`}
                  x={22 + c * 10}
                  y={17 + r * 10}
                  width="9"
                  height="9"
                  rx="1.5"
                  fill={obj ? `${accent}55` : "var(--soft, #f1f5f9)"}
                  stroke={obj ? accent : "var(--preview-line-strong, #cbd5e1)"}
                  strokeWidth="0.9"
                />
              );
            })
          )}
          <circle cx="46" cy="41" r="4" fill="#1baf7a" stroke="var(--preview-bg, #ffffff)" strokeWidth="1.2" />
          <circle cx="67" cy="52" r="3.6" fill="#e34948" stroke="var(--preview-bg, #ffffff)" strokeWidth="1.2" />
          <path d="M 80 42 L 92 42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <rect x="96" y="20" width="28" height="44" rx="4" fill={`${accent}14`} stroke={accent} strokeWidth="1.4" />
          <rect x="102" y="28" width="16" height="18" rx="3" fill={`${accent}45`} stroke={accent} strokeWidth="1.3" />
          <line x1="102" y1="54" x2="118" y2="54" stroke="#1baf7a" strokeWidth="2.4" strokeLinecap="round" />
        </g>
      );
    }
    if (k === "lidar-bev") {
      return (
        <g>
          <polygon points="24,62 56,16 116,16 124,62" fill={`${accent}0d`} stroke="#94a3b8" strokeWidth="1.1" strokeDasharray="3 2" />
          <circle cx="24" cy="62" r="4" fill="var(--ink, #0f172a)" />
          {[0.25, 0.5, 0.75].map((t, i) => (
            <path
              key={i}
              d={`M ${24 + t * 88} ${62 - t * 34} Q ${36 + t * 80} ${42 - t * 20} ${24 + t * 92} ${62 - t * 44}`}
              fill="none"
              stroke={accent}
              strokeWidth="1.2"
              strokeOpacity="0.45"
            />
          ))}
          <line x1="24" y1="62" x2="108" y2="26" stroke={accent} strokeWidth="1.4" />
          <line x1="24" y1="62" x2="118" y2="48" stroke="#eb6834" strokeWidth="1.4" />
          <rect x="66" y="28" width="16" height="14" rx="2" fill={`${accent}35`} stroke={accent} strokeWidth="1.5" />
          <rect x="92" y="42" width="18" height="12" rx="2" fill="#eb683430" stroke="#eb6834" strokeWidth="1.5" />
          <circle cx="68" cy="34" r="1.8" fill="#1baf7a" />
          <circle cx="74" cy="30" r="1.8" fill="#1baf7a" />
          <circle cx="95" cy="46" r="1.8" fill="#1baf7a" />
          <circle cx="106" cy="50" r="1.8" fill="#1baf7a" />
        </g>
      );
    }
    if (k === "active-eig") {
      return (
        <g>
          <circle cx="72" cy="42" r="28" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.2" strokeDasharray="3 2" />
          <rect x="64" y="34" width="16" height="16" rx="2" fill="var(--preview-stroke, #334155)" />
          <polygon points="72,42 104,22 108,52" fill="#1baf7a28" stroke="#1baf7a" strokeWidth="1.2" />
          <circle cx="100" cy="42" r="4.2" fill={accent} stroke="var(--preview-bg, #ffffff)" strokeWidth="1.2" />
          <path d="M 88 26 A 22 22 0 0 1 99 36" fill="none" stroke="#eb6834" strokeWidth="1.6" />
          <circle cx="44" cy="42" r="3" fill="#94a3b8" />
          <rect x="22" y="28" width="16" height="28" rx="2" fill="var(--soft, #f8fafc)" stroke="#94a3b8" strokeWidth="1" />
          <line x1="25" y1="36" x2="35" y2="36" stroke="#1baf7a" strokeWidth="2.2" />
          <line x1="25" y1="43" x2="32" y2="43" stroke={accent} strokeWidth="2.2" />
          <line x1="25" y1="50" x2="29" y2="50" stroke="#eb6834" strokeWidth="2.2" />
        </g>
      );
    }
    if (k === "pgd-robust") {
      return (
        <g>
          <path d="M 18 68 Q 72 52, 126 16" fill="none" stroke="var(--preview-stroke, #334155)" strokeWidth="1.6" />
          <path d="M 18 68 Q 72 52, 126 16 L 126 72 L 18 72 Z" fill="#e3494812" />
          <rect x="34" y="20" width="28" height="28" rx="2" fill={`${accent}1a`} stroke={accent} strokeWidth="1.3" strokeDasharray="3 2" />
          <circle cx="48" cy="34" r="3.5" fill={accent} />
          <polyline points="48,34 55,27 60,37 62,45" fill="none" stroke="#eb6834" strokeWidth="1.5" />
          <circle cx="62" cy="45" r="3" fill="#e34948" stroke="var(--preview-bg, #ffffff)" strokeWidth="1" />
          <circle cx="104" cy="54" r="3.2" fill="#1baf7a" />
        </g>
      );
    }
    if (k === "sparse-gp") {
      return (
        <g>
          <path d="M 16 48 Q 48 18, 76 44 T 128 36" fill="none" stroke={accent} strokeWidth="2" />
          <path d="M 16 32 Q 48 8, 76 34 T 128 22 L 128 50 Q 76 58, 48 36 Q 32 48, 16 62 Z" fill={`${accent}16`} />
          {[22, 32, 42, 58, 66, 86, 98, 118].map((x, i) => (
            <circle key={i} cx={x} cy={38 + ((i * 7) % 14) - 6} r="1.8" fill="#94a3b8" />
          ))}
          {[
            [36, 33],
            [74, 42],
            [110, 35]
          ].map(([x, y], i) => (
            <rect key={i} x={x - 3.5} y={y - 3.5} width="7" height="7" rx="1.5" fill="#eb6834" stroke="var(--preview-bg, #ffffff)" strokeWidth="1" />
          ))}
        </g>
      );
    }
    if (k === "nri-graph") {
      return (
        <g>
          <line x1="36" y1="26" x2="104" y2="26" stroke={accent} strokeWidth="1.8" />
          <line x1="36" y1="26" x2="46" y2="62" stroke="#eb6834" strokeWidth="1.5" strokeDasharray="3 2" />
          <line x1="104" y1="26" x2="96" y2="62" stroke="#1baf7a" strokeWidth="1.8" />
          <line x1="46" y1="62" x2="96" y2="62" stroke="#94a3b8" strokeWidth="1.2" />
          <line x1="36" y1="26" x2="96" y2="62" stroke={accent} strokeWidth="1.2" strokeOpacity="0.45" />
          <path d="M 108 18 Q 122 22, 118 34" fill="none" stroke="#1baf7a" strokeWidth="1.3" />
          <circle cx="36" cy="26" r="6" fill="var(--soft, #f8fafc)" stroke={accent} strokeWidth="1.8" />
          <circle cx="104" cy="26" r="6" fill="var(--soft, #f8fafc)" stroke="#1baf7a" strokeWidth="1.8" />
          <circle cx="46" cy="62" r="5.5" fill="var(--soft, #f8fafc)" stroke="#eb6834" strokeWidth="1.8" />
          <circle cx="96" cy="62" r="5.5" fill="var(--soft, #f8fafc)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.6" />
        </g>
      );
    }
    if (k === "smc-particle") {
      return (
        <g>
          <path d="M 20 56 Q 72 28, 126 36" fill="none" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" strokeDasharray="3 2" />
          <line x1="28" y1="54" x2="66" y2="42" stroke={accent} strokeWidth="1.2" />
          <line x1="66" y1="42" x2="108" y2="30" stroke="#1baf7a" strokeWidth="1.4" />
          <line x1="66" y1="42" x2="112" y2="44" stroke={accent} strokeWidth="1.4" />
          <circle cx="28" cy="24" r="2.2" fill="var(--preview-line-strong, #cbd5e1)" />
          <circle cx="28" cy="54" r="4.8" fill={accent} />
          <circle cx="66" cy="62" r="2" fill="var(--preview-line-strong, #cbd5e1)" />
          <circle cx="66" cy="42" r="5" fill={accent} />
          <circle cx="66" cy="24" r="3" fill="#eb6834" />
          <circle cx="108" cy="30" r="4.5" fill="#1baf7a" />
          <circle cx="112" cy="44" r="4" fill={accent} />
          <circle cx="114" cy="60" r="2" fill="var(--preview-line-strong, #cbd5e1)" />
        </g>
      );
    }
    if (k === "peft-merge") {
      return (
        <g>
          <rect x="18" y="18" width="22" height="18" rx="3" fill={`${accent}28`} stroke={accent} strokeWidth="1.4" />
          <rect x="18" y="48" width="22" height="18" rx="3" fill="#eb683428" stroke="#eb6834" strokeWidth="1.4" />
          <path d="M 40 27 L 64 42 M 40 57 L 64 42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <polygon points="72,30 84,42 72,54 60,42" fill="#1baf7a28" stroke="#1baf7a" strokeWidth="1.6" />
          <line x1="84" y1="42" x2="100" y2="42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.5" />
          <rect x="102" y="24" width="24" height="36" rx="4" fill={`${accent}18`} stroke="var(--ink, #0f172a)" strokeWidth="1.5" />
          <line x1="108" y1="34" x2="120" y2="34" stroke={accent} strokeWidth="2.2" />
          <line x1="108" y1="42" x2="120" y2="42" stroke="#1baf7a" strokeWidth="2.2" />
          <line x1="108" y1="50" x2="120" y2="50" stroke="#eb6834" strokeWidth="2.2" />
        </g>
      );
    }
    if (k === "sae-interp") {
      return (
        <g>
          {[24, 36, 48, 60].map((y, i) => (
            <rect key={i} x="20" y={y - 4} width="12" height="8" rx="2" fill={i % 2 === 0 ? accent : "#94a3b8"} />
          ))}
          <line x1="34" y1="42" x2="54" y2="20" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          <line x1="34" y1="42" x2="54" y2="42" stroke={accent} strokeWidth="1.3" />
          <line x1="34" y1="42" x2="54" y2="64" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          {[16, 26, 36, 46, 56, 66].map((y, i) => {
            const active = i === 1 || i === 4;
            return (
              <rect
                key={i}
                x="58"
                y={y - 3.5}
                width="28"
                height="7"
                rx="2"
                fill={active ? (i === 1 ? "#1baf7a" : accent) : "var(--soft, #f1f5f9)"}
                stroke={active ? "var(--ink, #0f172a)" : "var(--preview-line-strong, #cbd5e1)"}
                strokeWidth="1"
              />
            );
          })}
          <line x1="88" y1="26" x2="108" y2="42" stroke="#1baf7a" strokeWidth="1.3" />
          <line x1="88" y1="56" x2="108" y2="42" stroke={accent} strokeWidth="1.3" />
          {[24, 36, 48, 60].map((y, i) => (
            <rect key={i} x="112" y={y - 4} width="12" height="8" rx="2" fill={i % 2 === 0 ? accent : "#94a3b8"} />
          ))}
        </g>
      );
    }
    if (k === "bpe-yarn") {
      return (
        <g>
          <rect x="18" y="16" width="24" height="14" rx="3" fill={`${accent}25`} stroke={accent} strokeWidth="1.3" />
          <rect x="46" y="16" width="24" height="14" rx="3" fill="#eb683425" stroke="#eb6834" strokeWidth="1.3" />
          <path d="M 74 23 L 84 23" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <rect x="88" y="16" width="38" height="14" rx="3" fill="#1baf7a25" stroke="#1baf7a" strokeWidth="1.4" />
          <path d="M 18 48 Q 24 38, 30 48 T 42 48 T 54 48 T 66 48" fill="none" stroke={accent} strokeWidth="1.6" />
          <path d="M 70 48 Q 84 36, 98 48 T 126 48" fill="none" stroke="#eb6834" strokeWidth="1.6" strokeDasharray="3 2" />
          <line x1="18" y1="64" x2="126" y2="64" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
          <line x1="68" y1="36" x2="68" y2="68" stroke="#94a3b8" strokeWidth="1.1" strokeDasharray="2 2" />
        </g>
      );
    }
    if (k === "icl-induction") {
      return (
        <g>
          {[18, 40, 62, 84, 106].map((x, i) => (
            <rect
              key={i}
              x={x}
              y="52"
              width="18"
              height="16"
              rx="3"
              fill={i === 1 || i === 4 ? "#1baf7a28" : i === 0 || i === 3 ? `${accent}25` : "var(--soft, #f1f5f9)"}
              stroke={i === 1 || i === 4 ? "#1baf7a" : i === 0 || i === 3 ? accent : "#94a3b8"}
              strokeWidth="1.4"
            />
          ))}
          <path d="M 27 52 Q 38 34, 49 52" fill="none" stroke="#94a3b8" strokeWidth="1.4" strokeDasharray="2 2" />
          <path d="M 93 52 Q 71 14, 49 52" fill="none" stroke={accent} strokeWidth="1.8" />
          <path d="M 93 52 Q 104 34, 115 52" fill="none" stroke="#1baf7a" strokeWidth="1.8" />
          <circle cx="49" cy="52" r="2.8" fill={accent} />
          <circle cx="115" cy="52" r="2.8" fill="#1baf7a" />
        </g>
      );
    }
    if (k === "epipolar-flow") {
      return (
        <g>
          <polygon points="18,30 46,20 46,64 18,54" fill={`${accent}16`} stroke={accent} strokeWidth="1.4" />
          <polygon points="126,30 98,20 98,64 126,54" fill="#eb683416" stroke="#eb6834" strokeWidth="1.4" />
          <circle cx="72" cy="18" r="3.5" fill="var(--ink, #0f172a)" />
          <line x1="72" y1="18" x2="34" y2="42" stroke={accent} strokeWidth="1.3" />
          <line x1="72" y1="18" x2="110" y2="42" stroke="#eb6834" strokeWidth="1.3" />
          <line x1="98" y1="48" x2="124" y2="36" stroke="#1baf7a" strokeWidth="1.6" strokeDasharray="3 2" />
          <circle cx="34" cy="42" r="3" fill={accent} />
          <circle cx="110" cy="42" r="3" fill="#1baf7a" />
        </g>
      );
    }
    if (k === "pointnet-mil") {
      return (
        <g>
          {[
            [24, 24],
            [38, 20],
            [20, 42],
            [36, 38],
            [28, 56],
            [42, 54],
            [32, 30]
          ].map(([x, y], i) => (
            <circle key={i} cx={x} cy={y} r="2.8" fill={i % 2 === 0 ? accent : "var(--ink, #0f172a)"} />
          ))}
          <path d="M 48 24 L 68 38 M 48 42 L 68 42 M 48 56 L 68 46" stroke="#94a3b8" strokeWidth="1.2" />
          <rect x="70" y="24" width="12" height="36" rx="3" fill="#eb683428" stroke="#eb6834" strokeWidth="1.5" />
          <line x1="82" y1="42" x2="98" y2="42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.5" />
          <rect x="100" y="26" width="24" height="32" rx="4" fill="#1baf7a22" stroke="#1baf7a" strokeWidth="1.5" />
          <line x1="106" y1="36" x2="118" y2="36" stroke="#1baf7a" strokeWidth="2.4" strokeLinecap="round" />
          <line x1="106" y1="44" x2="114" y2="44" stroke={accent} strokeWidth="2.4" strokeLinecap="round" />
          <line x1="106" y1="52" x2="111" y2="52" stroke="#94a3b8" strokeWidth="2.4" strokeLinecap="round" />
        </g>
      );
    }

    // 0a. Airfoil (Kutta-Joukowski circulation & cambered wing)
    if (k.includes("airfoil")) {
      return (
        <g>
          <path d="M 14 26 Q 58 14, 128 28" fill="none" stroke="#64748b" strokeWidth="1.1" />
          <path d="M 14 36 Q 56 20, 128 38" fill="none" stroke={accent} strokeWidth="1.5" />
          <path d="M 14 54 Q 60 58, 128 52" fill="none" stroke="#64748b" strokeWidth="1.1" />
          <path
            d="M 32 45 C 32 34, 62 31, 108 43 C 78 49, 46 51, 32 45 Z"
            fill={`${accent}28`}
            stroke="var(--ink, #0f172a)"
            strokeWidth="1.6"
          />
          <line x1="24" y1="45" x2="116" y2="43" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 2" />
          <path d="M 76 23 A 18 18 0 0 1 94 34" fill="none" stroke="#eb6834" strokeWidth="1.4" />
          <polygon points="95,35 90,32 95,29" fill="#eb6834" />
        </g>
      );
    }

    // 0b. De Laval Nozzle (converging-diverging + shock diamonds)
    if (k.includes("nozzle")) {
      return (
        <g>
          <path
            d="M 16 18 C 36 18, 44 31, 56 31 C 74 31, 98 20, 126 16 L 126 68 C 98 64, 74 53, 56 53 C 44 53, 36 66, 16 66 Z"
            fill={`${accent}14`}
            stroke="var(--ink, #0f172a)"
            strokeWidth="1.6"
          />
          <line x1="16" y1="42" x2="128" y2="42" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 2" />
          <line x1="56" y1="26" x2="56" y2="58" stroke="#eb6834" strokeWidth="1.2" strokeDasharray="2 2" />
          <polygon points="62,33 80,42 62,51 74,42" fill="none" stroke={accent} strokeWidth="1.3" />
          <polygon points="84,31 106,42 84,53 96,42" fill="none" stroke={accent} strokeWidth="1.3" />
        </g>
      );
    }

    // 0c. Lattice Boltzmann Method (D2Q9 stencil)
    if (k.includes("lbm")) {
      const nodes = [
        [36, 22], [60, 22], [84, 22],
        [36, 42], [60, 42], [84, 42],
        [36, 62], [60, 62], [84, 62]
      ];
      return (
        <g>
          {nodes.map(([nx, ny], i) => (
            <circle
              key={i}
              cx={nx}
              cy={ny}
              r={nx === 60 && ny === 42 ? 3.5 : 2}
              fill={nx === 60 && ny === 42 ? accent : "#94a3b8"}
            />
          ))}
          {[
            [60, 42, 78, 42],
            [60, 42, 42, 42],
            [60, 42, 60, 26],
            [60, 42, 60, 58],
            [60, 42, 76, 27],
            [60, 42, 44, 27],
            [60, 42, 76, 57],
            [60, 42, 44, 57]
          ].map(([x1, y1, x2, y2], i) => (
            <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={accent} strokeWidth="1.2" />
          ))}
          <circle cx="112" cy="42" r="14" fill="var(--soft, #f1f5f9)" stroke="var(--ink, #0f172a)" strokeWidth="1.6" />
          <path d="M 94 34 L 100 37 L 94 40" fill="none" stroke="#eb6834" strokeWidth="1.3" />
        </g>
      );
    }

    // 0d. Shock Tube (Sod Riemann problem & x-t wave fan)
    if (k.includes("shocktube")) {
      return (
        <g>
          <rect x="16" y="14" width="112" height="16" rx="2" fill="var(--soft, #f8fafc)" stroke="var(--ink, #0f172a)" strokeWidth="1.3" />
          <rect x="16" y="14" width="52" height="16" rx="2" fill={`${accent}25`} />
          <line x1="68" y1="14" x2="68" y2="70" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 2" />
          <path d="M 68 70 L 34 36 M 68 70 L 46 36 M 68 70 L 58 36" stroke="#2a78d6" strokeWidth="1.2" />
          <line x1="68" y1="70" x2="86" y2="36" stroke="#1baf7a" strokeWidth="1.4" strokeDasharray="3 2" />
          <line x1="68" y1="70" x2="114" y2="36" stroke="#e34948" strokeWidth="1.8" />
          <line x1="16" y1="70" x2="128" y2="70" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
        </g>
      );
    }

    // 0e. Turbulence (Kolmogorov -5/3 cascade)
    if (k.includes("turbulence")) {
      return (
        <g>
          <path d="M 22 66 L 22 18 M 22 66 L 126 66" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <path
            d="M 26 26 Q 40 20, 56 28 L 116 60"
            fill="none"
            stroke={accent}
            strokeWidth="2"
          />
          <line x1="58" y1="24" x2="108" y2="51" stroke="#eb6834" strokeWidth="1.2" strokeDasharray="3 2" />
          <circle cx="96" cy="28" r="11" fill="none" stroke="#64748b" strokeWidth="1.2" />
          <circle cx="99" cy="27" r="6" fill="none" stroke={accent} strokeWidth="1.2" />
          <circle cx="101" cy="26" r="2.2" fill={accent} />
        </g>
      );
    }

    // 0f. BallTree (hierarchical bounding balls)
    if (k.includes("balltree")) {
      return (
        <g>
          <circle cx="48" cy="42" r="26" fill={`${accent}10`} stroke="#64748b" strokeWidth="1.2" strokeDasharray="3 2" />
          <circle cx="38" cy="34" r="12" fill={`${accent}22`} stroke={accent} strokeWidth="1.4" />
          <circle cx="56" cy="52" r="11" fill="#1baf7a22" stroke="#1baf7a" strokeWidth="1.4" />
          <circle cx="35" cy="32" r="2" fill="var(--ink, #0f172a)" />
          <circle cx="42" cy="37" r="2" fill="var(--ink, #0f172a)" />
          <circle cx="54" cy="50" r="2" fill="var(--ink, #0f172a)" />
          <circle cx="60" cy="55" r="2" fill="var(--ink, #0f172a)" />
          <circle cx="104" cy="22" r="4" fill="var(--ink, #0f172a)" />
          <circle cx="92" cy="46" r="3.5" fill={accent} />
          <circle cx="116" cy="46" r="3.5" fill="#1baf7a" />
          <line x1="104" y1="22" x2="92" y2="46" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <line x1="104" y1="22" x2="116" y2="46" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
        </g>
      );
    }

    // 0g. SIMP Topology Optimization
    if (k.includes("simp")) {
      return (
        <g>
          <path
            d="M 24 22 L 118 22 L 118 62 L 24 62 Z"
            fill={`${accent}26`}
            stroke="var(--ink, #0f172a)"
            strokeWidth="1.6"
          />
          <polygon points="32,29 64,29 44,54 32,54" fill="var(--preview-bg, #ffffff)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
          <polygon points="72,29 104,29 90,54 56,54" fill="var(--preview-bg, #ffffff)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
          <line x1="118" y1="10" x2="118" y2="21" stroke="#e34948" strokeWidth="1.8" />
          <polygon points="118,22 114,16 122,16" fill="#e34948" />
          <rect x="18" y="20" width="6" height="44" fill="var(--preview-stroke, #334155)" rx="1" />
        </g>
      );
    }

    // 0h. Pareto Frontier
    if (k.includes("pareto")) {
      return (
        <g>
          <path d="M 24 16 L 24 66 L 126 66" fill="none" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <path d="M 34 22 Q 52 54, 118 58" fill="none" stroke={accent} strokeWidth="1.8" />
          {[
            [62, 26], [78, 32], [90, 24], [102, 40], [72, 42]
          ].map(([cx, cy], i) => (
            <circle key={i} cx={cx} cy={cy} r="2.2" fill="#94a3b8" />
          ))}
          {[
            [35, 24], [47, 42], [68, 52], [94, 56], [116, 58]
          ].map(([cx, cy], i) => (
            <circle key={i} cx={cx} cy={cy} r="3" fill={accent} stroke="var(--preview-bg, #ffffff)" strokeWidth="1" />
          ))}
        </g>
      );
    }

    // 0i. Mohr's Circle
    if (k.includes("mohr")) {
      return (
        <g>
          <line x1="18" y1="42" x2="128" y2="42" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
          <line x1="36" y1="14" x2="36" y2="70" stroke="var(--preview-stroke, #334155)" strokeWidth="1.2" />
          <circle cx="76" cy="42" r="24" fill={`${accent}18`} stroke={accent} strokeWidth="1.8" />
          <line x1="60" y1="24" x2="92" y2="60" stroke="#eb6834" strokeWidth="1.5" />
          <circle cx="60" cy="24" r="2.6" fill="#eb6834" />
          <circle cx="92" cy="60" r="2.6" fill="#eb6834" />
          <circle cx="52" cy="42" r="2.5" fill="var(--ink, #0f172a)" />
          <circle cx="100" cy="42" r="2.5" fill="var(--ink, #0f172a)" />
        </g>
      );
    }

    // 0j. Euler Column Buckling
    if (k.includes("buckling")) {
      return (
        <g>
          <line x1="56" y1="68" x2="88" y2="68" stroke="var(--ink, #0f172a)" strokeWidth="2" />
          <line x1="72" y1="18" x2="72" y2="68" stroke="#94a3b8" strokeWidth="1.2" strokeDasharray="3 2" />
          <path d="M 72 68 C 94 52, 94 34, 72 18" fill="none" stroke={accent} strokeWidth="2.4" />
          <path d="M 72 68 C 52 52, 52 34, 72 18" fill="none" stroke={`${accent}55`} strokeWidth="1.4" strokeDasharray="2 2" />
          <line x1="72" y1="6" x2="72" y2="16" stroke="#e34948" strokeWidth="1.8" />
          <polygon points="72,18 68,12 76,12" fill="#e34948" />
        </g>
      );
    }

    // 0k. Newmark-Beta Time Integrator
    if (k.includes("newmark")) {
      return (
        <g>
          <line x1="16" y1="42" x2="128" y2="42" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.1" />
          <path
            d="M 18 22 C 30 18, 36 62, 48 62 C 60 62, 66 24, 78 24 C 90 24, 96 56, 108 56 C 118 56, 122 36, 128 36"
            fill="none"
            stroke={accent}
            strokeWidth="1.8"
          />
          {[
            [18, 22], [33, 42], [48, 62], [63, 42], [78, 24], [93, 42], [108, 56]
          ].map(([cx, cy], i) => (
            <circle key={i} cx={cx} cy={cy} r="2.4" fill="var(--preview-bg, #ffffff)" stroke="var(--ink, #0f172a)" strokeWidth="1.4" />
          ))}
        </g>
      );
    }

    // 0l. Euler Gimbal Rings / SO(3)
    if (k.includes("gimbal")) {
      return (
        <g>
          <ellipse cx="72" cy="42" rx="30" ry="26" fill="none" stroke="var(--preview-stroke, #334155)" strokeWidth="1.6" />
          <ellipse cx="72" cy="42" rx="22" ry="26" transform="rotate(28 72 42)" fill="none" stroke={accent} strokeWidth="1.6" />
          <ellipse cx="72" cy="42" rx="24" ry="11" transform="rotate(-18 72 42)" fill={`${accent}18`} stroke="#eb6834" strokeWidth="1.5" />
          <circle cx="72" cy="42" r="3" fill="var(--ink, #0f172a)" />
        </g>
      );
    }

    // 0m. Pose-Graph SLAM & Loop Closure
    if (k.includes("slam")) {
      const pts = [
        [26, 54], [48, 28], [86, 22], [116, 42], [96, 62], [56, 58]
      ];
      return (
        <g>
          <polyline
            points={pts.map((p) => p.join(",")).join(" ")}
            fill="none"
            stroke="var(--preview-stroke, #334155)"
            strokeWidth="1.6"
          />
          <line x1="26" y1="54" x2="56" y2="58" stroke="#1baf7a" strokeWidth="2" strokeDasharray="3 2" />
          {pts.map(([cx, cy], i) => (
            <circle key={i} cx={cx} cy={cy} r="3.2" fill={i === 0 || i === 5 ? "#1baf7a" : accent} stroke="var(--preview-bg, #ffffff)" strokeWidth="1" />
          ))}
          <polygon points="72,38 68,45 76,45" fill="#eb6834" />
        </g>
      );
    }

    // 0n. NeRF Ray Marching
    if (k.includes("nerf")) {
      return (
        <g>
          <polygon points="18,42 32,34 32,50" fill="var(--ink, #0f172a)" />
          <ellipse cx="90" cy="42" rx="26" ry="18" fill={`${accent}16`} stroke={accent} strokeWidth="1.4" strokeDasharray="3 2" />
          <line x1="32" y1="42" x2="126" y2="42" stroke={accent} strokeWidth="1.8" />
          {[68, 78, 88, 98, 108].map((x, i) => (
            <circle
              key={i}
              cx={x}
              cy={42}
              r={i === 2 ? 3.5 : 2.3}
              fill={i === 2 ? "#eb6834" : accent}
              stroke="var(--preview-bg, #ffffff)"
              strokeWidth="0.9"
            />
          ))}
        </g>
      );
    }

    // 0o. VICReg Joint-Embedding Representation
    if (k.includes("vicreg")) {
      return (
        <g>
          <rect x="16" y="18" width="22" height="16" rx="4" fill="var(--soft, #f1f5f9)" stroke="var(--sub, #475569)" strokeWidth="1.3" />
          <rect x="16" y="50" width="22" height="16" rx="4" fill="var(--soft, #f1f5f9)" stroke="var(--sub, #475569)" strokeWidth="1.3" />
          <line x1="38" y1="26" x2="54" y2="26" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <line x1="38" y1="58" x2="54" y2="58" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <rect x="54" y="18" width="24" height="16" rx="4" fill={`${accent}25`} stroke={accent} strokeWidth="1.5" />
          <rect x="54" y="50" width="24" height="16" rx="4" fill={`${accent}25`} stroke={accent} strokeWidth="1.5" />
          <line x1="66" y1="34" x2="66" y2="50" stroke="#1baf7a" strokeWidth="1.8" strokeDasharray="2 2" />
          {[0, 1, 2].map((r) =>
            [0, 1, 2].map((c) => (
              <rect
                key={`${r}-${c}`}
                x={92 + c * 11}
                y={26 + r * 11}
                width="9"
                height="9"
                rx="2"
                fill={r === c ? accent : "var(--line, #e2e8f0)"}
              />
            ))
          )}
        </g>
      );
    }

    // 0p. Rolling Shutter Skew
    if (k.includes("shutter")) {
      return (
        <g>
          {[20, 30, 40, 50, 60].map((y, idx) => (
            <line key={idx} x1="20" y1={y} x2="124" y2={y} stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          ))}
          <line x1="50" y1="16" x2="50" y2="68" stroke="#94a3b8" strokeWidth="2" strokeDasharray="3 2" />
          <line x1="48" y1="16" x2="94" y2="68" stroke={accent} strokeWidth="3" strokeLinecap="round" />
          <path d="M 56 26 L 76 26" stroke="#eb6834" strokeWidth="1.4" />
          <polygon points="78,26 73,23 73,29" fill="#eb6834" />
        </g>
      );
    }

    // 0q. Planar Robotic Manipulator (IK / Kinematics)
    if (k.includes("manipulator")) {
      return (
        <g>
          <rect x="20" y="60" width="24" height="8" rx="2" fill="var(--preview-stroke, #334155)" />
          <path d="M 48 18 A 54 54 0 0 1 114 54" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.2" strokeDasharray="3 2" />
          <line x1="32" y1="60" x2="62" y2="28" stroke="var(--ink, #0f172a)" strokeWidth="3" strokeLinecap="round" />
          <line x1="62" y1="28" x2="106" y2="40" stroke={accent} strokeWidth="2.6" strokeLinecap="round" />
          <circle cx="32" cy="60" r="4" fill="var(--preview-bg, #ffffff)" stroke="var(--ink, #0f172a)" strokeWidth="1.8" />
          <circle cx="62" cy="28" r="4" fill="var(--preview-bg, #ffffff)" stroke="var(--ink, #0f172a)" strokeWidth="1.8" />
          <circle cx="106" cy="40" r="3.5" fill="#eb6834" />
        </g>
      );
    }

    // 0r. Optical Tactile Sensor (GelSight / DIGIT)
    if (k.includes("tactile")) {
      return (
        <g>
          <circle cx="72" cy="24" r="14" fill="var(--soft, #f1f5f9)" stroke="var(--ink, #0f172a)" strokeWidth="1.6" />
          <path
            d="M 24 44 Q 48 44, 58 49 Q 72 56, 86 49 Q 96 44, 120 44 L 120 68 L 24 68 Z"
            fill={`${accent}24`}
            stroke={accent}
            strokeWidth="1.6"
          />
          {[36, 54, 72, 90, 108].map((x, i) => (
            <circle
              key={i}
              cx={x}
              cy={i === 2 ? 60 : i === 1 || i === 3 ? 56 : 53}
              r="2"
              fill={i === 2 ? "#e34948" : "var(--ink, #0f172a)"}
            />
          ))}
        </g>
      );
    }

    // 0s. Diffusion / Score Denoising Trajectories
    if (k.includes("diffusion")) {
      return (
        <g>
          {[
            [24, 24], [32, 34], [22, 48], [34, 58], [26, 66]
          ].map(([cx, cy], i) => (
            <circle key={i} cx={cx} cy={cy} r="2.2" fill="#94a3b8" />
          ))}
          <path d="M 32 34 C 58 26, 82 28, 108 28" fill="none" stroke={accent} strokeWidth="1.5" />
          <path d="M 24 24 C 56 18, 84 26, 108 28" fill="none" stroke={accent} strokeWidth="1.2" strokeDasharray="3 2" />
          <path d="M 34 58 C 60 56, 82 54, 108 54" fill="none" stroke="#6250d6" strokeWidth="1.5" />
          <path d="M 26 66 C 58 64, 84 56, 108 54" fill="none" stroke="#6250d6" strokeWidth="1.2" strokeDasharray="3 2" />
          <circle cx="110" cy="28" r="5" fill={`${accent}30`} stroke={accent} strokeWidth="1.6" />
          <circle cx="110" cy="54" r="5" fill="#6250d630" stroke="#6250d6" strokeWidth="1.6" />
        </g>
      );
    }

    // 0t. Roofline Compute vs Memory Bandwidth Model
    if (k.includes("roofline")) {
      return (
        <g>
          <path d="M 22 16 L 22 68 L 126 68" fill="none" stroke="var(--preview-stroke, #334155)" strokeWidth="1.4" />
          <path d="M 26 62 L 68 24 L 122 24" fill="none" stroke={accent} strokeWidth="2.2" />
          <line x1="68" y1="24" x2="68" y2="68" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.1" strokeDasharray="3 2" />
          <circle cx="68" cy="24" r="3" fill="var(--ink, #0f172a)" />
          <circle cx="46" cy="46" r="3.2" fill="#eb6834" />
          <circle cx="98" cy="30" r="3.2" fill="#1baf7a" />
        </g>
      );
    }

    // 0u. PDE Archetypes (Green's tent + wave / multigrid grid)
    if (k.includes("pde")) {
      return (
        <g>
          {[22, 36, 50, 64].map((y, idx) => (
            <line key={`h-${idx}`} x1="18" y1={y} x2="126" y2={y} stroke="var(--line, #e2e8f0)" strokeWidth="0.9" />
          ))}
          {[24, 48, 72, 96, 120].map((x, idx) => (
            <line key={`v-${idx}`} x1={x} y1="16" x2={x} y2="68" stroke="var(--line, #e2e8f0)" strokeWidth="0.9" />
          ))}
          <line x1="18" y1="64" x2="126" y2="64" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <polygon
            points="22,64 58,20 122,64"
            fill={`${accent}1c`}
            stroke={accent}
            strokeWidth="2"
            strokeLinejoin="round"
          />
          <path
            d="M 22 52 Q 40 38, 58 48 T 94 42 T 122 54"
            fill="none"
            stroke="#6250d6"
            strokeWidth="1.5"
            strokeDasharray="3 2"
          />
          <circle cx="58" cy="20" r="3.2" fill="#eb6834" stroke="var(--preview-bg, #ffffff)" strokeWidth="1" />
        </g>
      );
    }

    // 1. Vector field / conservation
    if (k.includes("vector") || k.includes("flux")) {
      const pts = [
        [24, 18, 12, -4],
        [52, 16, 14, 2],
        [82, 20, 10, 8],
        [110, 24, 6, 11],
        [24, 42, 14, 0],
        [54, 42, 12, -6],
        [84, 44, 11, 5],
        [112, 46, 8, 9],
        [26, 66, 11, 5],
        [56, 66, 13, 1],
        [86, 64, 12, -4],
        [114, 62, 10, -7]
      ];
      return (
        <g>
          <circle
            cx="72"
            cy="42"
            r="22"
            fill={`${accent}14`}
            stroke={accent}
            strokeWidth="1.2"
            strokeDasharray="3 2"
          />
          {pts.map(([x, y, dx, dy], i) => (
            <g key={i}>
              <line
                x1={x}
                y1={y}
                x2={x + dx}
                y2={y + dy}
                stroke={i % 3 === 0 ? accent : "var(--preview-stroke, #334155)"}
                strokeWidth="1.4"
                strokeLinecap="round"
              />
              <circle
                cx={x + dx}
                cy={y + dy}
                r="1.5"
                fill={i % 3 === 0 ? accent : "var(--preview-stroke, #334155)"}
              />
            </g>
          ))}
        </g>
      );
    }

    // 2. Flow matching / Drifting transport
    if (k.includes("flow") || k.includes("drift") || k.includes("transport")) {
      return (
        <g>
          <ellipse cx="26" cy="42" rx="12" ry="20" fill="var(--soft, #f1f5f9)" stroke="#94a3b8" strokeWidth="1.2" />
          <ellipse cx="114" cy="26" rx="11" ry="10" fill={`${accent}20`} stroke={accent} strokeWidth="1.4" />
          <ellipse cx="114" cy="58" rx="11" ry="10" fill={`${accent}20`} stroke={accent} strokeWidth="1.4" />
          <path d="M 32 30 C 60 22, 82 22, 104 25" fill="none" stroke={accent} strokeWidth="1.6" />
          <path d="M 34 38 C 62 34, 80 28, 103 28" fill="none" stroke="var(--sub, #475569)" strokeWidth="1.2" strokeDasharray="3 2" />
          <path d="M 34 48 C 62 52, 82 56, 103 57" fill="none" stroke={accent} strokeWidth="1.6" />
          <path d="M 31 56 C 58 62, 82 62, 104 60" fill="none" stroke="var(--sub, #475569)" strokeWidth="1.2" strokeDasharray="3 2" />
          <circle cx="104" cy="25" r="2.5" fill={accent} />
          <circle cx="103" cy="57" r="2.5" fill={accent} />
        </g>
      );
    }

    // 3. Conformal / UQ intervals
    if (k.includes("conformal") || k.includes("uq") || k.includes("band")) {
      return (
        <g>
          <path
            d="M 14 58 Q 46 32, 76 40 T 130 22 L 130 46 Q 100 54, 76 58 T 14 72 Z"
            fill={`${accent}22`}
            stroke="none"
          />
          <path
            d="M 14 65 Q 46 42, 76 49 T 130 34"
            fill="none"
            stroke={accent}
            strokeWidth="2"
          />
          {[
            [28, 56],
            [48, 44],
            [68, 51],
            [92, 42],
            [114, 32]
          ].map(([cx, cy], i) => (
            <circle key={i} cx={cx} cy={cy} r="2.5" fill="var(--ink, #0f172a)" stroke="var(--preview-bg, #ffffff)" strokeWidth="1" />
          ))}
          <circle cx="104" cy="64" r="3" fill="#e34948" />
        </g>
      );
    }

    // 4. Streamlines / shock cone (CFD)
    if (k.includes("stream") || k.includes("shock") || k.includes("cfd")) {
      return (
        <g>
          <path d="M 12 22 C 42 22, 56 16, 128 20" fill="none" stroke="#64748b" strokeWidth="1.2" />
          <path d="M 12 34 C 38 34, 48 25, 128 30" fill="none" stroke={accent} strokeWidth="1.6" />
          <path d="M 12 50 C 38 50, 48 59, 128 54" fill="none" stroke={accent} strokeWidth="1.6" />
          <path d="M 12 62 C 42 62, 56 68, 128 64" fill="none" stroke="#64748b" strokeWidth="1.2" />
          <ellipse cx="58" cy="42" rx="16" ry="7" fill="var(--ink, #0f172a)" />
          <path d="M 50 42 L 120 14 M 50 42 L 120 70" fill="none" stroke="#eb6834" strokeWidth="1.2" strokeDasharray="3 2" />
        </g>
      );
    }

    // 5. Spectral / FNO modes
    if (k.includes("spectral") || k.includes("fno") || k.includes("fourier")) {
      return (
        <g>
          {[18, 30, 42, 54, 66].map((y, idx) => (
            <line key={idx} x1="16" y1={y} x2="54" y2={y} stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          ))}
          {[16, 28, 40, 52].map((x, idx) => (
            <line key={idx} x1={x} y1="16" x2={x} y2="68" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          ))}
          <path d="M 60 42 L 76 42" stroke="var(--ink, #0f172a)" strokeWidth="1.4" />
          <rect x="82" y="20" width="8" height="44" rx="2" fill={accent} />
          <rect x="94" y="30" width="8" height="34" rx="2" fill={`${accent}aa`} />
          <rect x="106" y="42" width="8" height="22" rx="2" fill={`${accent}66`} />
          <rect x="118" y="52" width="8" height="12" rx="2" fill={`${accent}33`} />
        </g>
      );
    }

    // 6. Mesh tokens / Transolver
    if (k.includes("mesh") || k.includes("token") || k.includes("transolver")) {
      return (
        <g>
          <polygon points="22,60 38,24 56,52" fill={`${accent}15`} stroke="#64748b" strokeWidth="1.2" />
          <polygon points="38,24 66,22 56,52" fill={`${accent}25`} stroke="#64748b" strokeWidth="1.2" />
          <polygon points="56,52 66,22 76,58" fill={`${accent}10`} stroke="#64748b" strokeWidth="1.2" />
          <path d="M 80 40 L 94 40" stroke="var(--ink, #0f172a)" strokeWidth="1.4" />
          <rect x="98" y="18" width="28" height="12" rx="6" fill={accent} />
          <rect x="98" y="36" width="28" height="12" rx="6" fill="#6250d6" />
          <rect x="98" y="54" width="28" height="12" rx="6" fill="#1baf7a" />
        </g>
      );
    }

    // 7. NURBS / B-Rep CAD curve
    if (k.includes("nurbs") || k.includes("brep") || k.includes("cad") || k.includes("sketch")) {
      return (
        <g>
          <polyline
            points="20,62 44,18 96,20 122,58"
            fill="none"
            stroke="#94a3b8"
            strokeWidth="1.2"
            strokeDasharray="3 2"
          />
          <path
            d="M 20 62 C 44 18, 96 20, 122 58"
            fill="none"
            stroke={accent}
            strokeWidth="2.4"
          />
          {[
            [20, 62],
            [44, 18],
            [96, 20],
            [122, 58]
          ].map(([cx, cy], i) => (
            <circle key={i} cx={cx} cy={cy} r="3.5" fill="var(--preview-bg, #ffffff)" stroke={i === 1 || i === 2 ? accent : "var(--ink, #0f172a)"} strokeWidth="1.8" />
          ))}
        </g>
      );
    }

    // 8. Contour landscape / Adjoint trust region
    if (k.includes("contour") || k.includes("landscape") || k.includes("trust") || k.includes("adjoint")) {
      return (
        <g>
          <ellipse cx="86" cy="36" rx="40" ry="24" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.1" />
          <ellipse cx="86" cy="36" rx="28" ry="17" fill="none" stroke="#94a3b8" strokeWidth="1.1" />
          <ellipse cx="86" cy="36" rx="16" ry="9" fill={`${accent}18`} stroke={accent} strokeWidth="1.3" />
          <ellipse cx="44" cy="50" rx="20" ry="14" fill="none" stroke="#eb6834" strokeWidth="1.3" strokeDasharray="3 2" />
          <polyline points="28,60 44,50 64,42 84,36" fill="none" stroke="var(--ink, #0f172a)" strokeWidth="1.8" />
          <circle cx="84" cy="36" r="3" fill={accent} />
        </g>
      );
    }

    // 9. Bracket stresses / Winding SDF
    if (k.includes("bracket") || k.includes("stress") || k.includes("winding") || k.includes("sdf")) {
      return (
        <g>
          <path
            d="M 28 16 L 54 16 L 54 48 L 112 48 L 112 68 L 28 68 Z"
            fill={`${accent}22`}
            stroke="var(--ink, #0f172a)"
            strokeWidth="1.6"
          />
          <circle cx="54" cy="48" r="10" fill="#eb683466" />
          <circle cx="54" cy="48" r="5" fill="#e34948" />
          <line x1="102" y1="32" x2="102" y2="46" stroke="#e34948" strokeWidth="1.8" />
          <polygon points="102,48 98,42 106,42" fill="#e34948" />
        </g>
      );
    }

    // 10. Deformable grid / Hyperelasticity
    if (k.includes("deform") || k.includes("hyper") || k.includes("elastic")) {
      return (
        <g>
          {[0, 1, 2, 3].map((r) => (
            <path
              key={`r-${r}`}
              d={`M ${22 + r * 2} ${20 + r * 14} Q 72 ${18 + r * 16 + (r - 1.5) * 6}, ${118 - r * 2} ${20 + r * 14}`}
              fill="none"
              stroke={r === 1 || r === 2 ? accent : "#64748b"}
              strokeWidth="1.4"
            />
          ))}
          {[0, 1, 2, 3, 4].map((c) => (
            <path
              key={`c-${c}`}
              d={`M ${22 + c * 24} 20 Q ${22 + c * 24 + (c - 2) * 5} 42, ${22 + c * 24} 62`}
              fill="none"
              stroke="#94a3b8"
              strokeWidth="1.2"
            />
          ))}
        </g>
      );
    }

    // 11. Bounce curve / Contact LCP
    if (k.includes("bounce") || k.includes("contact") || k.includes("lcp")) {
      return (
        <g>
          <line x1="14" y1="64" x2="130" y2="64" stroke="var(--ink, #0f172a)" strokeWidth="1.8" />
          <path
            d="M 20 20 Q 38 64, 54 64 Q 72 28, 90 64 Q 104 46, 118 64"
            fill="none"
            stroke={accent}
            strokeWidth="2"
          />
          <polygon points="54,64 42,40 66,40" fill={`${accent}20`} stroke={accent} strokeWidth="1" strokeDasharray="2 2" />
          <circle cx="54" cy="58" r="5" fill="var(--preview-bg, #ffffff)" stroke="var(--ink, #0f172a)" strokeWidth="1.6" />
        </g>
      );
    }

    // 12. Crash patches / Buckling shell
    if (k.includes("crash") || k.includes("buckl") || k.includes("shell")) {
      return (
        <g>
          <rect x="18" y="24" width="12" height="36" fill="var(--preview-stroke, #334155)" rx="2" />
          <path
            d="M 30 30 L 48 22 L 62 34 L 78 24 L 94 28 L 122 28 L 122 56 L 94 56 L 78 60 L 62 50 L 48 62 L 30 54 Z"
            fill={`${accent}22`}
            stroke={accent}
            strokeWidth="1.6"
          />
          <line x1="48" y1="22" x2="48" y2="62" stroke="#e34948" strokeWidth="1.2" />
          <line x1="62" y1="34" x2="62" y2="50" stroke="#e34948" strokeWidth="1.2" />
        </g>
      );
    }

    // 13. Gaussian ellipses (3DGS)
    if (k.includes("gaussian") || k.includes("splat") || k.includes("3dgs")) {
      return (
        <g>
          <ellipse cx="48" cy="36" rx="20" ry="9" transform="rotate(-24 48 36)" fill={`${accent}35`} stroke={accent} strokeWidth="1.4" />
          <ellipse cx="78" cy="46" rx="22" ry="10" transform="rotate(18 78 46)" fill="#2a78d633" stroke="#2a78d6" strokeWidth="1.4" />
          <ellipse cx="96" cy="30" rx="14" ry="7" transform="rotate(-40 96 30)" fill="#eb683433" stroke="#eb6834" strokeWidth="1.4" />
          <circle cx="48" cy="36" r="2" fill="var(--ink, #0f172a)" />
          <circle cx="78" cy="46" r="2" fill="var(--ink, #0f172a)" />
          <circle cx="96" cy="30" r="2" fill="var(--ink, #0f172a)" />
        </g>
      );
    }

    // 14. Frustum rays (view synthesis / occupancy)
    if (k.includes("frustum") || k.includes("ray") || k.includes("view")) {
      return (
        <g>
          <polygon points="20,42 34,32 34,52" fill="var(--ink, #0f172a)" />
          <line x1="34" y1="36" x2="118" y2="18" stroke={accent} strokeWidth="1.4" />
          <line x1="34" y1="42" x2="122" y2="42" stroke={accent} strokeWidth="1.4" />
          <line x1="34" y1="48" x2="118" y2="66" stroke={accent} strokeWidth="1.4" />
          <rect x="80" y="24" width="24" height="36" rx="4" fill={`${accent}18`} stroke="var(--sub, #475569)" strokeWidth="1.3" />
          <circle cx="92" cy="42" r="4" fill={accent} />
        </g>
      );
    }

    // 15. JEPA nodes / World-model MPC
    if (k.includes("jepa") || k.includes("world") || k.includes("mpc")) {
      return (
        <g>
          <rect x="16" y="28" width="22" height="28" rx="5" fill="var(--soft, #f1f5f9)" stroke="var(--sub, #475569)" strokeWidth="1.4" />
          <rect x="58" y="22" width="26" height="24" rx="6" fill={`${accent}24`} stroke={accent} strokeWidth="1.6" />
          <rect x="104" y="28" width="22" height="28" rx="5" fill="var(--soft, #f1f5f9)" stroke="var(--ink, #0f172a)" strokeWidth="1.4" strokeDasharray="3 2" />
          <path d="M 38 40 L 56 34" stroke="var(--ink, #0f172a)" strokeWidth="1.4" />
          <path d="M 84 34 L 102 40" stroke={accent} strokeWidth="1.6" />
          <path d="M 71 58 L 71 48" stroke="#eb6834" strokeWidth="1.5" />
          <circle cx="71" cy="61" r="4" fill="#eb6834" />
        </g>
      );
    }

    // 16. Attention matrix / VLA tokenization
    if (k.includes("attention") || k.includes("matrix") || k.includes("vla") || k.includes("fast")) {
      const cells = [
        [0, 0, 0.9],
        [1, 0, 0.3],
        [2, 0, 0.15],
        [0, 1, 0.2],
        [1, 1, 0.85],
        [2, 1, 0.4],
        [0, 2, 0.1],
        [1, 2, 0.35],
        [2, 2, 0.92]
      ];
      return (
        <g>
          {cells.map(([c, r, a], idx) => (
            <rect
              key={idx}
              x={24 + c * 18}
              y={16 + r * 18}
              width="15"
              height="15"
              rx="3"
              fill={accent}
              fillOpacity={a}
            />
          ))}
          <path d="M 86 42 L 100 42" stroke="var(--ink, #0f172a)" strokeWidth="1.4" />
          <path d="M 104 54 Q 112 20, 126 36" fill="none" stroke={accent} strokeWidth="2.2" />
        </g>
      );
    }

    // 17b. Solver-in-the-Loop (SOL) & PINN collocation vs unrolled solver loop
    if (k === "sol") {
      return (
        <g>
          <rect x="16" y="24" width="32" height="36" rx="5" fill="var(--soft, #f1f5f9)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.5" />
          <text x="32" y="46" textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--ink, #0f172a)">P_s</text>
          <rect x="66" y="24" width="32" height="36" rx="5" fill={`${accent}22`} stroke={accent} strokeWidth="1.6" />
          <text x="82" y="46" textAnchor="middle" fontSize="10" fontWeight="700" fill={accent}>C_θ</text>
          <path d="M 48 42 L 64 42" stroke="var(--ink, #0f172a)" strokeWidth="1.6" />
          <polygon points="66,42 60,38.5 60,45.5" fill="var(--ink, #0f172a)" />
          <path d="M 98 42 L 122 42 Q 128 42, 128 50 L 128 62 Q 128 69, 120 69 L 24 69 Q 16 69, 16 62" fill="none" stroke="#1baf7a" strokeWidth="1.6" />
          <path d="M 118 22 Q 70 6, 24 22" fill="none" stroke="#eb6834" strokeWidth="1.4" strokeDasharray="3 2" />
          <polygon points="22,23 28,24 26,18" fill="#eb6834" />
        </g>
      );
    }

    // 17c. Half-Inverse Gradients (HIG): ellipse ravine + diagonal HIG vs GD zigzag
    if (k === "hig") {
      return (
        <g>
          <ellipse cx="72" cy="42" rx="50" ry="18" transform="rotate(-14 72 42)" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1.2" />
          <ellipse cx="72" cy="42" rx="30" ry="11" transform="rotate(-14 72 42)" fill="none" stroke="#94a3b8" strokeWidth="1.2" />
          <polyline points="30,22 42,48 56,28 68,46" fill="none" stroke="#eb6834" strokeWidth="1.5" />
          <line x1="30" y1="22" x2="72" y2="42" stroke={accent} strokeWidth="2.1" />
          <circle cx="30" cy="22" r="3.2" fill="var(--ink, #0f172a)" />
          <circle cx="72" cy="42" r="3.5" fill="#1baf7a" />
        </g>
      );
    }

    // 17d. Differentiable PDE Control vs PPO RL (1D wave steering to target)
    if (k === "pdecontrol") {
      return (
        <g>
          <line x1="16" y1="62" x2="128" y2="62" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          <path d="M 18 58 Q 42 54, 56 30 Q 68 12, 82 32 Q 98 56, 126 58" fill="none" stroke="#1baf7a" strokeWidth="1.7" strokeDasharray="3 2" />
          <path d="M 18 58 Q 38 46, 54 44 Q 72 40, 90 24 Q 108 42, 126 58" fill="none" stroke={accent} strokeWidth="2.0" />
          <path d="M 62 56 L 62 34 M 84 56 L 84 30" stroke="#eb6834" strokeWidth="1.6" />
          <polygon points="62,31 58.5,37 65.5,37" fill="#eb6834" />
          <polygon points="84,27 80.5,33 87.5,33" fill="#eb6834" />
        </g>
      );
    }

    // 17e. Lagrangian particles & Continuous Convolution (CConv) ball-to-cube kernel
    if (k === "cconv") {
      const pts: [number, number, string][] = [
        [48, 42, "var(--ink, #0f172a)"], [36, 34, accent], [58, 30, accent], [40, 54, accent],
        [62, 50, accent], [28, 48, "#94a3b8"], [72, 38, "#94a3b8"]
      ];
      return (
        <g>
          <circle cx="48" cy="42" r="24" fill={`${accent}14`} stroke={accent} strokeWidth="1.3" strokeDasharray="3 2" />
          {pts.map(([px, py, c], i) => (
            <circle key={i} cx={px} cy={py} r={i === 0 ? 4.2 : 3.2} fill={c} />
          ))}
          <path d="M 76 42 L 88 42" stroke="var(--ink, #0f172a)" strokeWidth="1.4" />
          <rect x="92" y="22" width="36" height="36" rx="3" fill="var(--soft, #f8fafc)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          {[0, 1, 2, 3].map((r) =>
            [0, 1, 2, 3].map((c) => (
              <rect
                key={`${r}-${c}`}
                x={94 + c * 8.2}
                y={24 + r * 8.2}
                width="7.2"
                height="7.2"
                fill={r + c < 3 ? accent : "#eb6834"}
                fillOpacity={0.22 + 0.16 * Math.abs(r - c)}
              />
            ))
          )}
        </g>
      );
    }

    // 17f. Autoregressive Rollout Stability, ACDM & tempoGAN advected frames
    if (k === "acdm") {
      return (
        <g>
          <rect x="18" y="24" width="24" height="36" rx="3" fill="var(--soft, #f8fafc)" stroke="var(--preview-stroke, #334155)" strokeWidth="1.3" />
          <rect x="52" y="20" width="24" height="36" rx="3" fill={`${accent}20`} stroke={accent} strokeWidth="1.5" />
          <rect x="86" y="16" width="24" height="36" rx="3" fill="#1baf7a22" stroke="#1baf7a" strokeWidth="1.5" />
          <path d="M 28 42 Q 36 30, 40 42" fill="none" stroke="var(--ink, #0f172a)" strokeWidth="1.4" />
          <path d="M 60 38 Q 68 24, 72 38" fill="none" stroke={accent} strokeWidth="1.5" />
          <path d="M 94 34 Q 102 20, 106 34" fill="none" stroke="#1baf7a" strokeWidth="1.5" />
          <path d="M 112 34 L 126 30" stroke="#eb6834" strokeWidth="1.4" strokeDasharray="2 2" />
          <polyline points="20,68 48,66 76,63 104,58 126,56" fill="none" stroke="#1baf7a" strokeWidth="1.5" />
          <polyline points="20,68 48,64 76,54 104,34 126,14" fill="none" stroke="#e34948" strokeWidth="1.3" strokeDasharray="3 2" />
        </g>
      );
    }

    // 17g. Diffusion Graph Nets (DGN): unstructured triangular mesh around ellipse
    if (k === "dgn") {
      return (
        <g>
          <polygon points="18,22 46,16 36,42" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          <polygon points="46,16 86,18 68,36" fill="none" stroke="#94a3b8" strokeWidth="1" />
          <polygon points="86,18 124,24 102,42" fill="none" stroke={accent} strokeWidth="1.1" />
          <polygon points="18,62 46,68 36,42" fill="none" stroke="var(--preview-line-strong, #cbd5e1)" strokeWidth="1" />
          <polygon points="46,68 86,66 68,48" fill="none" stroke="#94a3b8" strokeWidth="1" />
          <polygon points="86,66 124,60 102,42" fill="none" stroke="#eb6834" strokeWidth="1.1" />
          <ellipse cx="64" cy="42" rx="18" ry="9" transform="rotate(-12 64 42)" fill="var(--line, #e2e8f0)" stroke="var(--ink, #0f172a)" strokeWidth="1.6" />
          <circle cx="102" cy="42" r="3.5" fill={accent} />
          <circle cx="124" cy="24" r="3" fill={accent} />
          <circle cx="124" cy="60" r="3" fill="#eb6834" />
        </g>
      );
    }

    // 17h. Normalizing Flows & SMDP bimodal posterior warping
    if (k === "normflow") {
      return (
        <g>
          <circle cx="30" cy="42" r="14" fill="#94a3b822" stroke="#64748b" strokeWidth="1.3" strokeDasharray="3 2" />
          <path d="M 48 34 Q 68 20, 86 24" fill="none" stroke={accent} strokeWidth="1.6" />
          <path d="M 48 50 Q 68 64, 86 60" fill="none" stroke="#eb6834" strokeWidth="1.6" />
          <ellipse cx="108" cy="24" rx="16" ry="8" transform="rotate(-18 108 24)" fill={`${accent}28`} stroke={accent} strokeWidth="1.6" />
          <ellipse cx="108" cy="60" rx="16" ry="8" transform="rotate(18 108 60)" fill="#eb683428" stroke="#eb6834" strokeWidth="1.6" />
          <circle cx="30" cy="42" r="2.5" fill="var(--ink, #0f172a)" />
        </g>
      );
    }

    // 17. Puck trajectories / RTC async inpainting
    if (k.includes("puck") || k.includes("traject") || k.includes("rtc") || k.includes("async")) {
      return (
        <g>
          <path d="M 18 56 C 42 54, 52 34, 72 34" fill="none" stroke="var(--ink, #0f172a)" strokeWidth="2.2" />
          <path d="M 72 34 C 90 34, 102 22, 124 24" fill="none" stroke={accent} strokeWidth="2.2" />
          <path d="M 72 34 C 92 42, 108 56, 126 52" fill="none" stroke="#94a3b8" strokeWidth="1.4" strokeDasharray="3 2" />
          <line x1="72" y1="14" x2="72" y2="70" stroke="#eb6834" strokeWidth="1.2" strokeDasharray="3 2" />
          <circle cx="72" cy="34" r="4" fill="var(--preview-bg, #ffffff)" stroke="#eb6834" strokeWidth="1.8" />
        </g>
      );
    }

    // 18. Peg-in-hole / Impedance / Fallback
    return (
      <g>
        <path d="M 24 54 L 58 54 L 58 70 L 84 70 L 84 54 L 118 54" fill="none" stroke="var(--ink, #0f172a)" strokeWidth="2" />
        <rect x="63" y="20" width="16" height="38" rx="3" fill={`${accent}25`} stroke={accent} strokeWidth="1.8" />
        <path d="M 44 30 L 58 30 M 84 30 L 98 30" stroke="#1baf7a" strokeWidth="1.6" strokeDasharray="2 2" />
        <circle cx="71" cy="18" r="4" fill="var(--ink, #0f172a)" />
      </g>
    );
  };

  return (
    <svg
      viewBox="0 0 144 84"
      className="pe-preview-svg"
      aria-hidden="true"
    >
      <defs>
        <pattern
          id={`grid-${previewKind.replace(/[^a-zA-Z0-9]/g, "")}`}
          width="12"
          height="12"
          patternUnits="userSpaceOnUse"
        >
          <path
            d="M 12 0 L 0 0 0 12"
            fill="none"
            stroke="var(--preview-grid, rgba(15,23,42,0.05))"
            strokeWidth="0.7"
          />
        </pattern>
      </defs>
      <rect
        width="144"
        height="84"
        rx="8"
        fill="var(--preview-bg, #ffffff)"
        stroke="var(--line, #e2e8f0)"
        strokeWidth="1"
      />
      <rect
        width="144"
        height="84"
        rx="8"
        fill={`url(#grid-${previewKind.replace(/[^a-zA-Z0-9]/g, "")})`}
      />
      {renderArtwork()}
    </svg>
  );
};
