import { motion } from 'framer-motion'
import { BotanicalMark } from './BotanicalMark'

export function IntroLoader({ onSkip }: { onSkip: () => void }) {
  return (
    <motion.div
      initial={{ opacity: 1 }}
      exit={{ opacity: 0, transition: { duration: 0.45, ease: 'easeInOut' } }}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 100,
        background:
          'radial-gradient(circle at 50% 42%, rgba(46, 111, 78, 0.09), #f8f5ee 65%)',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        gap: '1.1rem',
      }}
    >
      <motion.div
        initial={{ scale: 0.88, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ duration: 0.5, ease: 'easeOut' }}
      >
        <BotanicalMark size={74} animate />
      </motion.div>
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.25, duration: 0.45 }}
        style={{ textAlign: 'center' }}
      >
        <div
          className="serif"
          style={{ fontSize: '2.1rem', fontWeight: 600, color: '#13261c' }}
        >
          FieldLeaf
        </div>
        <div
          className="mono"
          style={{
            fontSize: '0.72rem',
            letterSpacing: '0.18em',
            textTransform: 'uppercase',
            color: '#2a7b6f',
            marginTop: '0.25rem',
          }}
        >
          Digital Botanical Research Laboratory
        </div>
      </motion.div>
      <button
        type="button"
        className="btn btn-ghost"
        onClick={onSkip}
        style={{ marginTop: '0.6rem', fontSize: '0.8rem' }}
      >
        Enter immediately
      </button>
    </motion.div>
  )
}
