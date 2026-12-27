import type { CSSProperties } from 'react'

export type MossState =
  | 'idle'
  | 'greeting'
  | 'thinking'
  | 'answering'
  | 'happy'
  | 'sleeping'
  | 'error'

interface MossMascotProps {
  state?: MossState
  size?: number
  className?: string
  style?: CSSProperties
  title?: string
}

/**
 * Moss — animated SVG/CSS botanical kitten companion for FieldLeaf.
 * Respects `prefers-reduced-motion` and the app's `.reduced-motion` toggle.
 */
export function MossMascot({
  state = 'idle',
  size = 52,
  className = '',
  style,
  title = 'Moss, FieldLeaf botanical companion',
}: MossMascotProps) {
  const isSleeping = state === 'sleeping'
  const isHappy = state === 'happy'
  const isGreeting = state === 'greeting'
  const isThinking = state === 'thinking'
  const isAnswering = state === 'answering'
  const isError = state === 'error'

  return (
    <span
      className={`moss-wrap moss-state-${state} ${className}`}
      style={{ width: size, height: size, ...style }}
      role="img"
      aria-label={`${title} (${state})`}
    >
      <svg
        viewBox="0 0 96 96"
        width={size}
        height={size}
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="moss-svg"
        aria-hidden="true"
      >
        <defs>
          <radialGradient id="mossFur" cx="46%" cy="38%" r="60%">
            <stop offset="0%" stopColor="#f9f6ee" />
            <stop offset="68%" stopColor="#ebe5d5" />
            <stop offset="100%" stopColor="#d8d1be" />
          </radialGradient>
          <linearGradient id="mossLeaf" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#4f8f69" />
            <stop offset="100%" stopColor="#1e4d36" />
          </linearGradient>
        </defs>

        {/* Soft botanical halo */}
        <circle
          cx="48"
          cy="52"
          r="38"
          fill={isError ? 'rgba(159,18,57,0.08)' : 'rgba(46,111,78,0.10)'}
          className="moss-halo"
        />

        {/* Head & body group */}
        <g className="moss-body">
          {/* Curled tail */}
          <path
            d="M68 72C79 70 83 61 77 56C72 52 68 58 72 62"
            stroke="#5e7f68"
            strokeWidth="4.2"
            strokeLinecap="round"
            fill="none"
            className="moss-tail"
          />

          {/* Tiny body */}
          <ellipse
            cx="48"
            cy="72"
            rx="20"
            ry="13"
            fill="url(#mossFur)"
            stroke="#1e4d36"
            strokeWidth="2.2"
          />

          {/* Sage scarf / collar */}
          <path
            d="M34 65C41 70 55 70 62 65"
            stroke="#2a7b6f"
            strokeWidth="4.2"
            strokeLinecap="round"
          />

          {/* Ears */}
          <g className="moss-ear-left">
            <path
              d="M28 40L24 20L41 31Z"
              fill="url(#mossFur)"
              stroke="#1e4d36"
              strokeWidth="2.2"
              strokeLinejoin="round"
            />
            <path d="M29 36L27 25L37 31Z" fill="#d9a79c" opacity="0.7" />
          </g>
          <g className="moss-ear-right">
            <path
              d="M68 40L72 20L55 31Z"
              fill="url(#mossFur)"
              stroke="#1e4d36"
              strokeWidth="2.2"
              strokeLinejoin="round"
            />
            <path d="M67 36L69 25L59 31Z" fill="#d9a79c" opacity="0.7" />
          </g>

          {/* Little leaf sprout on top of head */}
          <g className="moss-sprout">
            <path
              d="M48 29C48 23 48 20 50 17"
              stroke="#1e4d36"
              strokeWidth="2.2"
              strokeLinecap="round"
            />
            <path
              d="M50 18C43 16 39 10 43 7C48 5 52 12 50 18Z"
              fill="url(#mossLeaf)"
              stroke="#13261c"
              strokeWidth="1.4"
            />
            <path
              d="M50 18C57 17 62 11 59 7C54 5 50 12 50 18Z"
              fill="#6ea680"
              stroke="#13261c"
              strokeWidth="1.4"
            />
          </g>

          {/* Head */}
          <ellipse
            cx="48"
            cy="47"
            rx="24"
            ry="20"
            fill="url(#mossFur)"
            stroke="#1e4d36"
            strokeWidth="2.3"
          />

          {/* Soft forehead moss markings */}
          <path d="M44 30V35M48 29V36M52 30V35" stroke="#5e7f68" strokeWidth="1.8" strokeLinecap="round" />

          {/* Cheeks */}
          <ellipse cx="33" cy="51" rx="4.2" ry="2.4" fill={isError ? '#fda4af' : '#d9a79c'} opacity={isHappy || isGreeting ? 0.72 : 0.45} />
          <ellipse cx="63" cy="51" rx="4.2" ry="2.4" fill={isError ? '#fda4af' : '#d9a79c'} opacity={isHappy || isGreeting ? 0.72 : 0.45} />

          {/* Eyes per state */}
          {isSleeping ? (
            <>
              <path d="M35 46C37 49 41 49 43 46" stroke="#13261c" strokeWidth="2.2" strokeLinecap="round" />
              <path d="M53 46C55 49 59 49 61 46" stroke="#13261c" strokeWidth="2.2" strokeLinecap="round" />
            </>
          ) : isHappy || isGreeting ? (
            <>
              <path d="M35 47C37 43 41 43 43 47" stroke="#13261c" strokeWidth="2.4" strokeLinecap="round" />
              <path d="M53 47C55 43 59 43 61 47" stroke="#13261c" strokeWidth="2.4" strokeLinecap="round" />
            </>
          ) : isError ? (
            <>
              <path d="M36 43L42 49M42 43L36 49" stroke="#9f1239" strokeWidth="2.2" strokeLinecap="round" />
              <path d="M54 43L60 49M60 43L54 49" stroke="#9f1239" strokeWidth="2.2" strokeLinecap="round" />
            </>
          ) : (
            <g className="moss-eyes">
              <circle cx="39" cy={isThinking ? '44' : '46'} r="3.4" fill="#13261c" />
              <circle cx="57" cy={isThinking ? '44' : '46'} r="3.4" fill="#13261c" />
              <circle cx="40.2" cy={isThinking ? '42.8' : '44.8'} r="1.2" fill="#f8f5ee" />
              <circle cx="58.2" cy={isThinking ? '42.8' : '44.8'} r="1.2" fill="#f8f5ee" />
            </g>
          )}

          {/* Nose & Mouth */}
          <path d="M46.4 51L49.6 51L48 53Z" fill="#b4756a" />
          {isError ? (
            <path d="M44 57C46 54.5 50 54.5 52 57" stroke="#13261c" strokeWidth="1.9" strokeLinecap="round" />
          ) : isAnswering ? (
            <ellipse cx="48" cy="56.5" rx="2.6" ry="2.2" fill="#13261c" className="moss-mouth-talk" />
          ) : isSleeping ? (
            <path d="M46 56H50" stroke="#13261c" strokeWidth="1.8" strokeLinecap="round" />
          ) : (
            <path
              d="M44 55C45.3 57 47 57 48 55C49 57 50.7 57 52 55"
              stroke="#13261c"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Whiskers */}
          <path d="M26 48L32 49M26 52L32 51.5" stroke="#4b5d52" strokeWidth="1.3" strokeLinecap="round" />
          <path d="M70 48L64 49M70 52L64 51.5" stroke="#4b5d52" strokeWidth="1.3" strokeLinecap="round" />

          {/* Greeting waving paw */}
          {isGreeting && (
            <g className="moss-paw-wave">
              <ellipse cx="26" cy="65" rx="5.5" ry="6.5" fill="url(#mossFur)" stroke="#1e4d36" strokeWidth="2" />
              <circle cx="26" cy="64" r="1.8" fill="#d9a79c" />
            </g>
          )}
        </g>

        {/* State indicators */}
        {isThinking && (
          <g className="moss-think-dots" fill="#2a7b6f">
            <circle cx="71" cy="21" r="2.6" />
            <circle cx="78" cy="16" r="3.2" />
            <circle cx="86" cy="13" r="2.1" />
          </g>
        )}

        {isSleeping && (
          <g className="moss-zzz" fill="#4b5d52" fontFamily="var(--font-mono)" fontWeight="700">
            <text x="68" y="29" fontSize="9">z</text>
            <text x="75" y="21" fontSize="11">Z</text>
          </g>
        )}

        {isHappy && (
          <g className="moss-sparkle" fill="#2e6f4e">
            <path d="M18 22L19.5 25.5L23 27L19.5 28.5L18 32L16.5 28.5L13 27L16.5 25.5Z" />
            <path d="M79 25L80.2 27.8L83 29L80.2 30.2L79 33L77.8 30.2L75 29L77.8 27.8Z" />
          </g>
        )}
      </svg>
    </span>
  )
}
