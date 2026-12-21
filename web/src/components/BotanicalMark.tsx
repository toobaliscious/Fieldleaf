import { motion } from 'framer-motion'

export function BotanicalMark({ size = 40, animate = false }: { size?: number; animate?: boolean }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 48 48"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect
        x="1"
        y="1"
        width="46"
        height="46"
        rx="12"
        fill="#f2eee4"
        stroke="rgba(30, 77, 54, 0.25)"
        strokeWidth="1.4"
      />
      <motion.path
        d="M12 36C12 22.5 22.5 12 36 12C36 25.5 25.5 36 12 36Z"
        fill="rgba(46,111,78,0.14)"
        stroke="#1e4d36"
        strokeWidth="1.8"
        strokeLinejoin="round"
        initial={animate ? { pathLength: 0, opacity: 0.3 } : false}
        animate={animate ? { pathLength: 1, opacity: 1 } : undefined}
        transition={{ duration: 1.0, ease: 'easeInOut' }}
      />
      <motion.path
        d="M14 34L33 15"
        stroke="#2a7b6f"
        strokeWidth="1.5"
        strokeLinecap="round"
        initial={animate ? { pathLength: 0 } : false}
        animate={animate ? { pathLength: 1 } : undefined}
        transition={{ duration: 0.75, delay: 0.25, ease: 'easeOut' }}
      />
      <motion.path
        d="M21 27L21 19.5M21 27L28.5 27M26 22L26 17.5"
        stroke="#2a7b6f"
        strokeWidth="1.25"
        strokeLinecap="round"
        initial={animate ? { pathLength: 0, opacity: 0 } : false}
        animate={animate ? { pathLength: 1, opacity: 1 } : undefined}
        transition={{ duration: 0.6, delay: 0.55, ease: 'easeOut' }}
      />
      <circle cx="36" cy="12" r="2.6" fill="#1e4d36" />
    </svg>
  )
}
