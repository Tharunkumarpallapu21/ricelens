import { useEffect, useState, type ReactNode } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { AnimatePresence, motion } from 'motion/react';
import { Menu, Moon, Sun, X } from 'lucide-react';
import { useTheme } from '@/app/ThemeContext';
import { MOTION_EASE, MOTION_SPRING } from '@/utils/motion';

const NAV_ITEMS = [
  { to: '/camera', label: 'Live camera' },
  { to: '/inspect', label: 'Upload photo' },
  { to: '/varieties', label: 'Varieties' },
  { to: '/history', label: 'History' },
];

export function AppShell({ children }: { children: ReactNode }) {
  const { theme, toggleTheme } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const isFullOpticalCamera = location.pathname === '/camera';

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  // Optical camera view owns the entire viewport cleanly like a native camera app
  if (isFullOpticalCamera) {
    return (
      <div className="min-h-screen bg-[#080C0A] text-[#FFFFFF]">
        <a href="#main-content" className="gv-skip-link">
          Skip to camera controls
        </a>
        <main id="main-content">{children}</main>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-page)] text-[var(--text-primary)]">
      <a href="#main-content" className="gv-skip-link">
        Skip to main content
      </a>

      <header
        className="sticky top-0 z-40 border-b border-[var(--border-subtle)] bg-[var(--bg-header)] backdrop-blur-md"
        style={{ height: 'var(--header-height)' }}
      >
        <div className="gv-container h-full flex items-center justify-between gap-4">
          <Link
            to="/"
            className="flex items-center gap-2 no-underline text-[var(--text-primary)] shrink-0"
            aria-label="RiceLens Home"
          >
            <svg width="16" height="20" viewBox="0 0 14 18" fill="none" aria-hidden="true">
              <path
                d="M7 1C10.8 4.2 12 8.2 12 10.6C12 14.1 9.8 17 7 17C4.2 17 2 14.1 2 10.6C2 8.2 3.2 4.2 7 1Z"
                fill="var(--color-forest)"
              />
              <path
                d="M7 3.6C8.2 6.8 8.2 11.4 7 14.5"
                stroke="var(--color-gold)"
                strokeWidth="1.25"
                strokeLinecap="round"
              />
            </svg>
            <span className="font-display text-[20px] font-semibold tracking-[-0.035em]">
              RiceLens
            </span>
          </Link>

          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-1 lg:gap-2"
          >
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  [
                    'relative px-3.5 py-2 text-[13.5px] font-medium no-underline whitespace-nowrap rounded-full',
                    isActive
                      ? 'text-[var(--text-primary)] font-semibold'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                  ].join(' ')
                }
              >
                {({ isActive }) => (
                  <>
                    <span className="relative z-10">{item.label}</span>
                    {isActive && (
                      <motion.span
                        layoutId="rl-nav-indicator"
                        transition={MOTION_SPRING.nav}
                        aria-hidden="true"
                        className="absolute inset-x-3 bottom-0.5 h-[2px]"
                        style={{ backgroundColor: 'var(--color-forest)' }}
                      />
                    )}
                  </>
                )}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={toggleTheme}
              className="gv-btn-ghost h-9 w-9 p-0 border border-[var(--border-subtle)] rounded-full"
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            >
              {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
            </button>

            <button
              type="button"
              onClick={() => setMobileOpen((v) => !v)}
              className="md:hidden gv-btn-ghost h-9 w-9 p-0 border border-[var(--border-subtle)] rounded-full"
              aria-label={mobileOpen ? 'Close menu' : 'Open menu'}
              aria-expanded={mobileOpen}
              aria-controls="mobile-nav-drawer"
            >
              {mobileOpen ? <X size={16} /> : <Menu size={16} />}
            </button>
          </div>
        </div>

        <AnimatePresence>
          {mobileOpen && (
            <motion.nav
              id="mobile-nav-drawer"
              aria-label="Mobile navigation"
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.2, ease: MOTION_EASE.editorial }}
              className="md:hidden border-b border-[var(--border-default)] bg-[var(--bg-surface)] shadow-[var(--shadow-sm)]"
            >
              <div className="gv-container py-2 flex flex-col">
                {NAV_ITEMS.map((item) => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    className={({ isActive }) =>
                      [
                        'px-2 py-3 text-[14px] no-underline border-b last:border-b-0 border-[var(--border-subtle)] flex items-center justify-between',
                        isActive
                          ? 'font-semibold text-[var(--text-accent)]'
                          : 'text-[var(--text-secondary)]',
                      ].join(' ')
                    }
                  >
                    <span>{item.label}</span>
                  </NavLink>
                ))}
              </div>
            </motion.nav>
          )}
        </AnimatePresence>
      </header>

      <main id="main-content" className="flex-1 flex flex-col overflow-x-clip">
        {children}
      </main>
    </div>
  );
}
