// Offline fallback catalog — shown (clearly labelled) only when the API is unreachable,
// so the UI still renders. Live data always comes from the backend when available.
export const FALLBACK_SIGNS = [
  { slug: 'hello', english: 'Hello', urdu: 'السلام علیکم', roman_urdu: 'Assalam-o-Alaikum', category: 'Greetings', description: 'Open palm raised near the forehead, a respectful greeting.', is_dynamic: true },
  { slug: 'thank_you', english: 'Thank you', urdu: 'شکریہ', roman_urdu: 'Shukriya', category: 'Greetings', description: 'Fingertips touch the chin and move outward toward the other person.', is_dynamic: true },
  { slug: 'please', english: 'Please', urdu: 'براہ کرم', roman_urdu: 'Barah-e-karam', category: 'Greetings', description: 'Open palm circles gently over the chest.', is_dynamic: true },
  { slug: 'yes', english: 'Yes', urdu: 'جی ہاں', roman_urdu: 'Ji haan', category: 'Daily', description: 'Fist nods up and down like a head nodding.', is_dynamic: true },
  { slug: 'no', english: 'No', urdu: 'نہیں', roman_urdu: 'Nahi', category: 'Daily', description: 'Index and middle fingers snap down to the thumb.', is_dynamic: true },
  { slug: 'water', english: 'Water', urdu: 'پانی', roman_urdu: 'Paani', category: 'Daily', description: 'W handshape taps the chin twice.', is_dynamic: true },
  { slug: 'food', english: 'Food', urdu: 'کھانا', roman_urdu: 'Khana', category: 'Daily', description: 'Fingertips tap the mouth, as if eating.', is_dynamic: true },
  { slug: 'help', english: 'Help', urdu: 'مدد', roman_urdu: 'Madad', category: 'Emergency', description: 'One fist rests on the open palm and both lift together.', is_dynamic: true },
  { slug: 'doctor', english: 'Doctor', urdu: 'ڈاکٹر', roman_urdu: 'Doctor', category: 'Emergency', description: 'Fingertips tap the inside of the wrist, checking a pulse.', is_dynamic: true },
  { slug: 'hospital', english: 'Hospital', urdu: 'ہسپتال', roman_urdu: 'Haspatal', category: 'Emergency', description: 'Cross shape drawn on the upper arm.', is_dynamic: true },
  { slug: 'mother', english: 'Mother', urdu: 'امّی', roman_urdu: 'Ammi', category: 'Family', description: 'Open hand, thumb taps the chin.', is_dynamic: false },
  { slug: 'father', english: 'Father', urdu: 'ابّو', roman_urdu: 'Abbu', category: 'Family', description: 'Open hand, thumb taps the forehead.', is_dynamic: false },
  { slug: 'friend', english: 'Friend', urdu: 'دوست', roman_urdu: 'Dost', category: 'Family', description: 'Index fingers hook together, then reverse.', is_dynamic: true },
  { slug: 'school', english: 'School', urdu: 'اسکول', roman_urdu: 'School', category: 'Places', description: 'Hands clap twice, palms together.', is_dynamic: true },
  { slug: 'home', english: 'Home', urdu: 'گھر', roman_urdu: 'Ghar', category: 'Places', description: 'Fingertips touch cheek, then move to the jaw.', is_dynamic: true },
  { slug: 'pakistan', english: 'Pakistan', urdu: 'پاکستان', roman_urdu: 'Pakistan', category: 'Places', description: 'A proud sign for the country, hand raised.', is_dynamic: true },
];

export const FALLBACK_EMERGENCY = [
  { english: 'I need help', urdu: 'مجھے مدد چاہیے', roman_urdu: 'Mujhe madad chahiye', sign_slugs: ['help'] },
  { english: 'Call a doctor', urdu: 'ڈاکٹر کو بلائیں', roman_urdu: 'Doctor ko bulayein', sign_slugs: ['doctor'] },
  { english: 'Take me to the hospital', urdu: 'مجھے ہسپتال لے چلیں', roman_urdu: 'Mujhe haspatal le chalein', sign_slugs: ['hospital'] },
  { english: 'I need water', urdu: 'مجھے پانی چاہیے', roman_urdu: 'Mujhe paani chahiye', sign_slugs: ['water'] },
  { english: 'I am in pain', urdu: 'مجھے تکلیف ہے', roman_urdu: 'Mujhe takleef hai', sign_slugs: ['help'] },
  { english: 'Call my family', urdu: 'میرے گھر والوں کو بلائیں', roman_urdu: 'Mere ghar walon ko bulayein', sign_slugs: ['home'] },
];

const hashSeed = (s) => [...String(s)].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);

// Procedural synthetic landmark sequence: 30 frames × 126 floats
// (2 hands × 21 landmarks × xyz), matching the /api/recognize contract.
// This is a labelled demo generator, NOT real MediaPipe extraction.
export function generateDemoSequence(slug, framesCount = 30) {
  const seed = hashSeed(slug);
  const phase = (seed % 628) / 100;
  const freq = 1 + (seed % 3);
  const amp = 0.05 + ((seed >> 3) % 5) * 0.015;
  const baseX = 0.35 + ((seed >> 5) % 30) / 100;
  const baseY = 0.35 + ((seed >> 7) % 30) / 100;
  const frames = [];
  for (let f = 0; f < framesCount; f++) {
    const t = f / (framesCount - 1);
    const frame = [];
    for (let hand = 0; hand < 2; hand++) {
      const hx = hand === 0 ? baseX : 1 - baseX;
      const hy = hand === 0 ? baseY : baseY + 0.12;
      const sway = Math.sin(t * Math.PI * 2 * freq + phase + hand * 0.7) * amp;
      const lift = Math.cos(t * Math.PI * 2 * freq + phase) * amp * 0.8;
      for (let lm = 0; lm < 21; lm++) {
        const finger = Math.floor(lm / 4);
        const joint = lm % 4;
        const spread = (finger - 2) * 0.028;
        const curl = Math.sin(t * Math.PI * 2 + phase + finger) * 0.012 * joint;
        frame.push(
          +(hx + spread + sway + curl).toFixed(5),
          +(hy - joint * 0.035 + lift + Math.abs(spread) * 0.4).toFixed(5),
          +(Math.sin(t * Math.PI + lm * 0.3 + phase) * 0.02).toFixed(5),
        );
      }
    }
    frames.push(frame);
  }
  return frames;
}

export const DEMO_SIGNS = ['hello', 'thank_you', 'help', 'water', 'yes', 'no'];
