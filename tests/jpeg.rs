//! JPEG decoder tests.
//!
//! Fixture provenance: the base64 JPEGs below were generated 2026-12-17
//! with Python Pillow 10.2.0 (libjpeg) from synthetic images (gradients,
//! rectangles, a filled circle), except RESTART_16X16, which Pillow
//! cannot emit (no restart-interval option): it was hand-encoded
//! DC-only blocks reusing Pillow's DQT/DHT segments, with DRI=1 and
//! RST0-RST2 markers, and verified to decode in Pillow/libjpeg to the
//! exact quadrant values asserted here. The progressive fixtures use
//! Pillow `progressive=True` (libjpeg's default scan script: DC first
//! Al=1, AC first bands Al=2/Al=1, AC refinement 2->1 and 1->0, DC
//! refinement 1->0, with EOBRUN). EXIF tests splice crafted APP1
//! segments (both TIFF byte orders) into the fixtures above. Expected
//! means/pixels are Pillow's decode converted to `L` (BT.601), so
//! tolerances cover nearest-neighbour chroma upsampling vs libjpeg's
//! fancy upsampling.

use mm_ai_train_engine::image::parse_image;
use mm_ai_train_engine::jpeg::{decode_jpeg, is_jpeg};

fn b64(s: &str) -> Vec<u8> {
    let val = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a') as u32 + 26,
            b'0'..=b'9' => (c - b'0') as u32 + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let clean: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut out = Vec::new();
    for chunk in clean.chunks(4) {
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        let mut acc = 0u32;
        for &c in chunk {
            acc = (acc << 6) | val(c);
        }
        // Padding chars already contributed zero bits above, so
        // `acc` is 24-bit aligned; no extra shift (shifting by
        // 6*pad would overflow and corrupt the last byte).
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    out
}

/// 32x24 colour, 4:2:0, quality 90: gradient + white ellipse.
const COLOR_420: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAYACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4e0nwT0/d/pX19+zN/wAE+PEPxu0MeItQ1KHwr4ZmiY2N+0S3ct3IsrRsqwrIpRVMb5ZyDnbtDAkr59pPgnp+7/Sv2q0SPTotGsE0hbVNJW3jFmtkFEAh2jyxHt+XZtxjHGMYr9BzXP61uWi9X1PE4az6rXpOVGVmrH5f/Gv9gjXPgnpi61Y6lD4o8OxRqby+EK2klrIZFRVMRkYsrF0wyknO7IUAFvMdJ8Ffd/d/pX7I6pHZS6ZeJqSwPpzQuLlboKYjFtO8Pu424znPGM5r869J8FdP3f6V8diM7qwh+9lqf0lwbxViG3TxD1jbXvf/ACMPSfBP3f3f6V9E/Bz4o658PNJTSJLVNV0eJCLa2JELQMXLsQ4UlgSzZDZ7YIAIJRXw+Kx1eLumf5r8K5ti6EoypzszqfGnxB1j4hWY09LVdM0uRR59uGErSsGDAlyoIAKjAGO+ScgDG0nwV9393+lFFfD4/H4io3KUj+p+HcyxM2pOWp//2Q==";

/// 16x16 colour, 4:4:4, quality 95: red field, blue square.
const COLOR_444: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAQABADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4m8a+Nf8AhD/s3/Es+0faN/8Ay22bdu3/AGTn736V0eB/gf8A8Rm/tD/hQ+q/VfZf8uva8/tfaf8ATyny8vs/O9+ltf7w8W/Fv/iFv1L/AGL6x9Y9p/y89ny+z9n/ANO53vz+Vrdb6Hgrxr/wmH2n/iWfZ/s+z/ltv3bt3+yMfd/Wjxw8D/8AiDP9n/8ACh9a+te1/wCXXsuT2Xs/+nlTm5vaeVrdb6HhJ4t/8RS+u/7F9X+r+z/5ee05vae0/wCncLW5PO9+ltTxr4K/4TD7N/xM/s/2ff8A8sd+7dt/2hj7v60eB/jh/wAQZ/tD/hP+tfWvZf8AL32XJ7L2n/Tupzc3tPK1ut9Dxb8JP+IpfUv9t+r/AFf2n/Lv2nN7T2f/AE8ha3J53v0tqeCvBX/CH/af+Jn9o+0bP+WOzbt3f7Rz979KPHDxw/4jN/Z//Cf9V+q+1/5e+15/a+z/AOndPl5fZ+d79LanhJ4Sf8Qt+u/7b9Y+sez/AOXfs+X2ftP+nk735/K1ut9P/9k=";

/// 24x16 colour, 4:2:2, quality 90: green top half, white bottom half.
const COLOR_422: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQABgDASEAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDEor8nP5ECigD9RqK/WD+uwooA/9k=";

/// 32x16 colour, 4:1:1, quality 90: blue left half, yellow right half.
const COLOR_411: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDzyiiiv6TPHPvOiiiv8Zz+gz//2Q==";

/// 32x32 grayscale, quality 92: black filled circle on white (shapes-like).
const GRAY_CIRCLE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/wAALCAAgACABAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEBAAA/AP1Tryr41/tT/s+/s7fZY/jH8UdK8P3d7saCw2y3d88b+Ztm+y26STCEmGRfNKeXuXbu3EAnwU/an/Z9/aJ+1R/Bz4o6V4gu7Le09htltL5I08vdN9luEjmMIM0a+aE8vc23duBA9Vryr9qf41/8M7fs++NvjHHp/wBtu/D+nj7BA0XmRvfTypb2vmr5kZMInmiMm1w3lh9uWwD/ADmeP/H/AIy+KfjLVviD8QfEN3rniHXLg3N9fXJG+V8AAAABURVCoiKAiIqqoVVAB4A8f+MvhZ4y0n4g/D7xDd6H4h0O4FzY31sRvifBBBBBV0ZSyOjAo6MysGViD/Rn+yx8a/8Ahon9n3wT8Y5NP+xXfiDTz9vgWLy40voJXt7ryl8yQiEzwymPc5byym7DZAP2p/gp/wANE/s++Nvg5HqH2K78QaePsE7S+XGl9BKlxa+a3lyEQmeGISbULeWX24bBH85nj/wB4y+FnjLVvh98QfD13ofiHQ7g219Y3IG+J8AggglXRlKujqSjoyspZWBJ4A8AeMvin4y0n4ffD7w9d654h1y4FtY2NsBvlfBJJJIVEVQzu7EIiKzMVVSR/Rn+yx8FP+Gdv2ffBPwck1D7bd+H9PP2+dZfMje+nle4uvKby4yYRPNKI9yBvLCbstkn1WvKvjX+yx+z7+0T9lk+Mfwu0rxBd2WxYL/dLaXyRp5m2H7VbvHMYQZpG8ov5e5t23cAQfBT9lj9n39nb7VJ8HPhdpXh+7vd6z3+6W7vnjfy90P2q4eSYQkwxt5Qfy9y7tu4kn1Wv//Z";

/// 24x24 colour, 4:2:0, quality 88, optimize=True (custom Huffman tables).
const COLOR_OPTIMIZED: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAQDAwMDAgQDAwMEBAQFBgoGBgUFBgwICQcKDgwPDg4MDQ0PERYTDxAVEQ0NExoTFRcYGRkZDxIbHRsYHRYYGRj/2wBDAQQEBAYFBgsGBgsYEA0QGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBj/wAARCAAYABgDASIAAhEBAxEB/8QAFwABAQEBAAAAAAAAAAAAAAAAAAcECP/EACQQAAAEBgICAwAAAAAAAAAAAAEFERIAAgMEExQhQQcxFhcy/8QAFwEAAwEAAAAAAAAAAAAAAAAAAAUGB//EACMRAAEEAQMFAQEAAAAAAAAAAAECBBEhBQADYQYSMUFRcZH/2gAMAwEAAhEDEQA/AMRWV3xya0i0toZ7qqrKbglVAGYeZhAPQDFL+krrQf8AIaO1jXFrCx6fl7lReFavadQ8Jau+cvw7WOljVHsWZ6dorF6Vq9RYoxHqvqt8zfFq1PaExJgGZAPsePVXM38T9JdJMHrAO3Y7yuYEkdsEj0RdTdRFfeUjQrviY1qlplQwXVJH03BMigEwcyiIehCEUvzbq75MzDtY6uREexZWL2ivTpXJ3CLvB5BWRY7bpaYKhY5BIrgxI41A53HJxr/daIV3BJo8EA3yJg86mhWaXxMa0jItr4LqkrKjQmRQGUeJgEPQjFL+7brQZ8eo7WNMuyLHp+mNVF5Ry9L3CEGQwbHIqSt1thRHg2D+URI4NaMdnX+NSpDTdKQryKI/bBg8i/5qaGhpfHJrVMjKvnuqqPqNCVUAJQ4lAA9AEIQhkhCdtIQgQBQA8AaWbm4rcUVrMk2SfJP06//Z";

/// 13x11 colour, 4:2:0, quality 90 (odd size: MCU padding exercised).
const COLOR_ODD: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAALAA0DASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD0f4C/AXw/8UvB95quq3mpW9xDfvaqtnLGqFRHGwJDIxzlz39K82+L3g6y8AfETVtB0+WeaztPK2PcsrSHdCjnJUAdWPbpiuOor63LchzfB59ic0xOZyq4aomoUHC0abbi01Lmd7JNfCvi8j82rYrD1MLChCiozW8r6vfpb9eh/9k=";

/// 16x16 grayscale with DRI=1 / RST0-RST2; quadrant grays 152/104/140/116.
const RESTART_16X16: &str = "/9j/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/wAALCAAQABABAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/90ABAAB/9oACAEBAAA/APQK/9Dz+v/R6Cv/0ufr/9k=";

/// 16x16 progressive (SOF2), solid mid-gray (mean/center/corner 0.502).
const PROGRESSIVE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wgARCAAQABADASIAAhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAAAP/EABQBAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhADEAAAAQP/xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAEFAh//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAEDAQE/AX//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAECAQE/AX//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAY/Ah//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAE/IR//2gAMAwEAAgADAAAAEAP/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAEDAQE/EH//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAECAQE/EH//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAE/EB//2Q==";

/// 48x32 colour, 4:2:0, quality 90, progressive (libjpeg default 10-scan script: DC/AC first + refinement, EOBRUN): patterned gradient + ellipse + rectangle + diagonal.
const COLOR_PROG: &str = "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";

/// 37x23 colour, 4:2:2, quality 88, progressive (odd size, MCU padding).
const COLOR_PROG_ODD: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAQDAwMDAgQDAwMEBAQFBgoGBgUFBgwICQcKDgwPDg4MDQ0PERYTDxAVEQ0NExoTFRcYGRkZDxIbHRsYHRYYGRj/2wBDAQQEBAYFBgsGBgsYEA0QGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBj/wgARCAAXACUDASEAAhEBAxEB/8QAGgAAAgMBAQAAAAAAAAAAAAAAAAcEBggDBf/EABoBAAICAwAAAAAAAAAAAAAAAAUGAwcBAgT/2gAMAwEAAhADEAAAAVq3XkBYOyidXJz2HXdOa1hPqUDB5JgyuXIBSogeO5yJxn//xAAdEAACAwADAQEAAAAAAAAAAAADBAIFBgABEhYi/9oACAEBAAEFAkheuqVIhSI5WYK+eeKKTYeh16QvJkVYpoSlGEJWTNgZnMe+AB+p3AFKXqvdtJaZs9VkPttPz//EACkRAAIABAMGBwAAAAAAAAAAAAECAAMEEQUxYRIhM0FRoQYQIiNxgbH/2gAIAQMBAT8BrkZ/bTMwPS5frf8ACIoZU5pNwpzPLUxIW8zbjD6RZm1Pn8NM9eijU9hvhfErW33GgyA5AfUYTLeqqVpkzaMQqpbWp6fhplqebH57Dy//xAAlEQABAwIFBAMAAAAAAAAAAAABAgMEABETFDGhsQUQIkFRUvH/2gAIAQIBAT8Bnzsz09DxOo3971MlYylKA+eLU3LbSCCoanmo0/EiZb6q2/b064R4p1NJjtgWIvUGWG5Ckq9jimkEea9T2//EACsQAAIBAgQEBAcAAAAAAAAAAAECAwARBBIhUQUTIvAQMUFxMjVCUmGj0v/aAAgBAQAGPwIbihkT3O1NFNilzuhU5VuBWGaKRZFhvfSxN7VhYpLLIua6NoR5UNjSQC1x8R3NF3YKoFyT6UcPwZRkVskmMcdC6fT9x79aR1n501rSyYg3zHfv8eCYzF5ib5CEGpbvWuZxg8qHUDBRNodizA61icTw9hBJEECEKOnqA8vavmf6Y/5r/8QAIBABAAIDAAICAwAAAAAAAAAAAREhADFBUWEQkXHB8P/aAAgBAQABPyG7HBw0RCKK/JwBuZuQJIqT9GbsOfpgvx5xPrTOBZyx+nLMcHK1xIddv9wMf9ZeAG1cc3SKfSz+jXJYM6aZUWhTHiJ0eylHFOiJh6WjQ4Ib7JBPSNaKoasxKNigGOITZNfEn//aAAwDAQACAAMAAAAQIe9CTs//xAAhEQEAAgICAQUBAAAAAAAAAAABESEAUTFhkRBBccHw8f/aAAgBAwEBPxChpSD9rfWFkpkvP3MMPCoiRGJK4cF9APP8y3AUomV0GyOpE1ibNdJKAJRA4yEGsJ4nvoJX4oXCff0ohbQGYADwBV+n/8QAIhEBAAEDBAEFAAAAAAAAAAAAAREAQWEhMVGBoRBxkbHx/9oACAECAQE/EBkhGXDS5sbzzrU7wKjnVD7/AGgBnZU5U5p1R7Al+VkdzUTjscrg8ulAgq6kq3VZ3rbGk7W3wtwqeyWCwe3l9P/EACAQAQEAAwACAQUAAAAAAAAAAAERACExQVFhEHGBsfD/2gAIAQEAAT8Q6QQp19P95uKO/ZTbvgcfvNXDfTcnlB1Rjsp84KNEUoeuYNaH0LiR1iNvc70ezoeHOWE+A9P4/Vw3Frz5FoKXQpYHmAZUqaqGgAVXmD9eYm1jQXWpSxIiHF8p8C6LyAtpg5o7i9sdZysaahUAoKwZe+D5LohhIBFS7FAc9aCYhx4kPox//9k=";

/// 40x28 grayscale, quality 90, progressive (6 scans).
const GRAY_PROG: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/wgALCAAcACgBAREA/8QAHAAAAQQDAQAAAAAAAAAAAAAABwIEBggAAwUJ/9oACAEBAAAAARQ2VZUZcAE4W5ySqSI9VGNFtM4sDIP/xAAdEAACAgIDAQAAAAAAAAAAAAAEBQIDAQYABxAR/9oACAEBAAEFAliXEsF7AMFkTer6LkD5QxWO+wSoPNqhNdr3lPV+zYth1+0GhsKkExDKEoenY+g7MyKKeCB1TyAsFrsG2Im7lJ0yY//EADAQAAICAAQCBgoDAAAAAAAAAAECAxEABBIhMWEFEBNBUdEVIiMyQ1NiY4GhsdLh/9oACAEBAAY/ArI2wY8pCJnHxH93/cKZMnl3i71S1J/O+Hz6SrFDE4SVZlpo7alvkfHh+8Z30boOVRDlsuRWnVYuX6uBrlXO00bdq4Rjyo+XWl9G0L+fH/bBklymlF9dvaKa8e/E+Vzkyw0oYPtcZ30nfZbphZIvheNxXXmB9tv4x0lDLOzxwTSQp46O0J0E8SLA2PDBRl1LYFHCukEauGrUFF4S0i3vgD54AYLTXdY//8QAHxABAAICAgMBAQAAAAAAAAAAAREhADFBYVFxgRCx/9oACAEBAAE/IQMYbcWTsK9dB7XJ9wh61/BQmFxxhuZRNKrJIn0uoUZliCzRI6p1JRYxGDxcZJT9npf1GCFK1mD8XysB4fxkeje1qZYDCLwlzYfCz9YolQh9sAIGUKNGQ0CJCowmvKGSciGojDVzHeUCbvAnB3wiB77z/9oACAEBAAAAENe8n//EAB8QAQEAAgICAwEAAAAAAAAAAAERACExURBBYXGBkf/aAAgBAQABPxA/JhQzqb3o2tEcdDQkOHStNIjQ3kO9BNLR9NPuyLJEXBsEsrSWnmoJ3nUHEuVS7hCLBNtA0RTevB51bBSLBuiuhxO+J0KlFX2yuddYiaCjrLeFDKCccltQwFJQf0/vk0Q5wK82LiqJOkCOnDIMellkBFpE9SnX1rN+Dq1AgUMXGt8Z8YYKcEq6MgNnhoBqrrP/2Q==";

/// 32x16 grayscale progressive with DRI=2 restart markers in both
/// the DC-initial and AC-initial scans; hand-encoded (Pillow cannot
/// emit restart intervals) reusing Pillow's DQT/DHT segments, verified
/// to decode identically in Pillow/libjpeg.
const GRAY_PROG_RESTART: &str = "/9j/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/xAAfAAABBQEBAQEBAQAAAAAAAAAAAQIDBAUGBwgJCgv/xAC1EAACAQMDAgQDBQUEBAAAAX0BAgMABBEFEiExQQYTUWEHInEUMoGRoQgjQrHBFVLR8CQzYnKCCQoWFxgZGiUmJygpKjQ1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4eLj5OXm5+jp6vHy8/T19vf4+fr/3QAEAAL/wgALCAAQACABAREA/9oACAEBAAAAALTv/9Czb//R1KH/0mP/AP/aAAgBAQABPwB6Wv/QqWv/0ar/0o6Nf//Z";

fn check(
    name: &str,
    fixture: &str,
    width: usize,
    height: usize,
    mean: f32,
    center: f32,
    corner: f32,
) {
    let bytes = b64(fixture);
    assert!(is_jpeg(&bytes), "{name}: is_jpeg");
    let img = decode_jpeg(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!((img.width, img.height), (width, height), "{name} size");
    assert_eq!(img.pixels.len(), width * height, "{name} pixel count");
    assert!(
        img.pixels.iter().all(|p| (0.0..=1.0).contains(p)),
        "{name}: pixels out of 0..=1"
    );
    let got_mean = img.pixels.iter().sum::<f32>() / img.pixels.len() as f32;
    let got_center = img.pixels[(height / 2) * width + width / 2];
    let got_corner = img.pixels[0];
    assert!(
        (got_mean - mean).abs() < 0.01,
        "{name} mean {got_mean:.4} vs libjpeg {mean:.4}"
    );
    assert!(
        (got_center - center).abs() < 0.03,
        "{name} center {got_center:.4} vs libjpeg {center:.4}"
    );
    assert!(
        (got_corner - corner).abs() < 0.03,
        "{name} corner {got_corner:.4} vs libjpeg {corner:.4}"
    );
}

#[test]
fn decodes_colour_subsampling_variants() {
    check("4:2:0", COLOR_420, 32, 24, 0.6023, 0.9922, 0.0627);
    check("4:4:4", COLOR_444, 16, 16, 0.2893, 0.2000, 0.3137);
    check("4:2:2", COLOR_422, 24, 16, 0.7020, 0.9412, 0.4627);
    check("4:1:1", COLOR_411, 32, 16, 0.5824, 0.7608, 0.4039);
    check(
        "optimized Huffman",
        COLOR_OPTIMIZED,
        24,
        24,
        0.5792,
        0.8157,
        0.4588,
    );
    check("odd 13x11", COLOR_ODD, 13, 11, 0.5392, 0.8863, 0.4392);
}

#[test]
fn decodes_grayscale_shapes_image() {
    check("gray circle", GRAY_CIRCLE, 32, 32, 0.6991, 0.0, 1.0);
    let img = decode_jpeg(&b64(GRAY_CIRCLE)).unwrap();
    // Shapes-like: dark centre, light corners, survives CNN resize.
    assert!(img.pixels[16 * 32 + 16] < 0.05);
    assert!(img.pixels[0] > 0.95 && img.pixels[31 * 32 + 31] > 0.95);
    let small = img.resized_square(8);
    assert_eq!((small.width, small.height), (8, 8));
    assert!(small.pixels[4 * 8 + 4] < 0.2);
}

#[test]
fn decodes_restart_markers() {
    let img = decode_jpeg(&b64(RESTART_16X16)).unwrap();
    assert_eq!((img.width, img.height), (16, 16));
    // Exact in libjpeg; DC-only blocks, so near-exact here too. This
    // fails if DC prediction is not reset at each RSTn.
    let quadrants = [
        (4, 4, 152.0 / 255.0),
        (12, 4, 104.0 / 255.0),
        (4, 12, 140.0 / 255.0),
        (12, 12, 116.0 / 255.0),
    ];
    for (x, y, want) in quadrants {
        let got = img.pixels[y * 16 + x];
        assert!((got - want).abs() < 0.01, "({x},{y}) {got:.4} vs {want:.4}");
    }
    let mean = img.pixels.iter().sum::<f32>() / img.pixels.len() as f32;
    assert!((mean - 0.5020).abs() < 0.01, "mean {mean:.4}");
}

#[test]
fn decodes_progressive_variants() {
    // libjpeg default progressive script: spectral selection +
    // successive approximation DC/AC first and refinement, EOBRUN.
    check("prog 4:2:0", COLOR_PROG, 48, 32, 0.5443, 0.2980, 0.1059);
    check(
        "prog odd 4:2:2",
        COLOR_PROG_ODD,
        37,
        23,
        0.6511,
        0.9804,
        0.1137,
    );
    check("prog gray", GRAY_PROG, 40, 28, 0.3921, 0.0, 0.0);
    check("prog solid", PROGRESSIVE, 16, 16, 0.5020, 0.5020, 0.5020);
    check(
        "prog restart DRI=2",
        GRAY_PROG_RESTART,
        32,
        16,
        0.5156,
        0.4902,
        0.5216,
    );
    // Same image through the generic loader train/predict use.
    let img = parse_image(&b64(COLOR_PROG)).unwrap();
    assert_eq!((img.width, img.height), (48, 32));
}

/// Split a JPEG into (prefix before first SOS, scans, suffix from
/// EOI), where each scan is its SOS segment + entropy data. Only
/// used on the grayscale progressive fixture (no restart markers).
fn split_scans(bytes: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>, Vec<u8>) {
    let mut pos = 2usize;
    let mut prefix_end = None;
    let mut scans = Vec::new();
    loop {
        assert_eq!(bytes[pos], 0xFF, "marker expected at {pos}");
        let marker = bytes[pos + 1];
        if marker == 0xD9 {
            return (
                bytes[..prefix_end.unwrap()].to_vec(),
                scans,
                bytes[pos..].to_vec(),
            );
        }
        let len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        if marker != 0xDA {
            pos += 2 + len;
            continue;
        }
        if prefix_end.is_none() {
            prefix_end = Some(pos);
        }
        // Entropy data runs to the next real marker.
        let mut end = pos + 2 + len;
        while end + 1 < bytes.len() && !(bytes[end] == 0xFF && bytes[end + 1] != 0x00) {
            end += if bytes[end] == 0xFF { 2 } else { 1 };
        }
        assert!(end + 1 < bytes.len(), "scan at {pos} has no end marker");
        scans.push(bytes[pos..end].to_vec());
        pos = end;
        // DHT/DQT segments between scans belong to the following
        // scan for our splice purposes: fold them into it by
        // extending the next scan backwards. Simpler: attach any
        // inter-scan segments to the previous scan's tail is wrong
        // (tables must precede use), so instead record them as
        // their own chunk and let callers reassemble in order.
        let seg_start = pos;
        while bytes[pos + 1] != 0xDA && bytes[pos + 1] != 0xD9 {
            let l = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
            pos += 2 + l;
        }
        if pos > seg_start {
            scans.push(bytes[seg_start..pos].to_vec());
        }
    }
}

#[test]
fn progressive_dc_only_and_out_of_order_scans() {
    let bytes = b64(GRAY_PROG);
    let (prefix, chunks, eoi) = split_scans(&bytes);
    // chunks alternate scan / inter-scan table segments; first chunk
    // is the DC initial scan.
    let mut dc_only = prefix.clone();
    dc_only.extend_from_slice(&chunks[0]);
    dc_only.extend_from_slice(&eoi);
    let img = decode_jpeg(&dc_only).unwrap();
    assert_eq!((img.width, img.height), (40, 28));
    let mean = img.pixels.iter().sum::<f32>() / img.pixels.len() as f32;
    assert!((mean - 0.3921).abs() < 0.05, "DC-only mean {mean:.4}");

    // Repeating the DC initial scan is a clear error, not a re-decode.
    let mut dup = prefix.clone();
    dup.extend_from_slice(&chunks[0]);
    dup.extend_from_slice(&chunks[0]);
    for chunk in &chunks[1..] {
        dup.extend_from_slice(chunk);
    }
    dup.extend_from_slice(&eoi);
    let err = decode_jpeg(&dup).unwrap_err().to_string();
    assert!(err.contains("duplicate"), "{err}");

    // Dropping the DC initial scan leaves refinement/AC scans with
    // no initial scan to refine (or no DC at all): clear error.
    let mut no_dc = prefix;
    for chunk in &chunks[1..] {
        no_dc.extend_from_slice(chunk);
    }
    no_dc.extend_from_slice(&eoi);
    assert!(decode_jpeg(&no_dc).is_err());
}

// ---------------------------------------------------------- EXIF tests

/// APP1 EXIF segment with a single orientation entry, either TIFF
/// byte order.
fn exif_app1(orientation: u16, little: bool) -> Vec<u8> {
    let (u16b, u32b): (fn(u16) -> [u8; 2], fn(u32) -> [u8; 4]) = if little {
        (u16::to_le_bytes, u32::to_le_bytes)
    } else {
        (u16::to_be_bytes, u32::to_be_bytes)
    };
    let mut body = b"Exif\0\0".to_vec();
    body.extend_from_slice(if little { b"II" } else { b"MM" });
    body.extend_from_slice(&u16b(42));
    body.extend_from_slice(&u32b(8));
    body.extend_from_slice(&u16b(1));
    body.extend_from_slice(&u16b(0x0112));
    body.extend_from_slice(&u16b(3)); // SHORT
    body.extend_from_slice(&u32b(1));
    body.extend_from_slice(&u16b(orientation));
    body.extend_from_slice(&[0, 0]);
    body.extend_from_slice(&u32b(0));
    let mut segment = vec![0xFF, 0xE1];
    segment.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    segment.extend_from_slice(&body);
    segment
}

/// Splice a segment in after SOI (and after APP0 JFIF if present).
fn splice_segment(jpeg: &[u8], segment: &[u8]) -> Vec<u8> {
    let mut pos = 2usize;
    if jpeg.len() > 4 && jpeg[2] == 0xFF && jpeg[3] == 0xE0 {
        pos += 2 + u16::from_be_bytes([jpeg[4], jpeg[5]]) as usize;
    }
    let mut out = jpeg[..pos].to_vec();
    out.extend_from_slice(segment);
    out.extend_from_slice(&jpeg[pos..]);
    out
}

#[test]
fn exif_orientation_applied_all_eight_both_endiannesses() {
    // RESTART_16X16 quadrants: TL 152, TR 104, BL 140, BR 116.
    // Expected [TL, TR, BL, BR] after each orientation, by hand.
    let expected: [[f32; 4]; 8] = [
        [152.0, 104.0, 140.0, 116.0], // 1 normal
        [104.0, 152.0, 116.0, 140.0], // 2 flip horizontal
        [116.0, 140.0, 104.0, 152.0], // 3 rotate 180
        [140.0, 116.0, 152.0, 104.0], // 4 flip vertical
        [152.0, 140.0, 104.0, 116.0], // 5 transpose
        [140.0, 152.0, 116.0, 104.0], // 6 rotate 90 CW
        [116.0, 104.0, 140.0, 152.0], // 7 transverse
        [104.0, 116.0, 152.0, 140.0], // 8 rotate 90 CCW
    ];
    let base = b64(RESTART_16X16);
    for orientation in 1..=8u16 {
        for little in [true, false] {
            let jpeg = splice_segment(&base, &exif_app1(orientation, little));
            let img = decode_jpeg(&jpeg).unwrap();
            assert_eq!((img.width, img.height), (16, 16));
            let quadrants = [
                img.pixels[4 * 16 + 4],
                img.pixels[4 * 16 + 12],
                img.pixels[12 * 16 + 4],
                img.pixels[12 * 16 + 12],
            ];
            for (got, want) in quadrants.iter().zip(&expected[orientation as usize - 1]) {
                assert!(
                    (got - want / 255.0).abs() < 0.01,
                    "orientation {orientation} little={little}: {got:.4} vs {want}"
                );
            }
        }
    }
    // Non-square: orientations 5-8 swap dimensions, 1-4 keep them.
    let odd = b64(COLOR_ODD); // 13x11
    let img = decode_jpeg(&splice_segment(&odd, &exif_app1(6, false))).unwrap();
    assert_eq!((img.width, img.height), (11, 13));
    let img = decode_jpeg(&splice_segment(&odd, &exif_app1(2, true))).unwrap();
    assert_eq!((img.width, img.height), (13, 11));
    // Progressive + EXIF: rotation is a pure pixel permutation.
    let prog = b64(COLOR_PROG);
    let plain = decode_jpeg(&prog).unwrap();
    let rotated = decode_jpeg(&splice_segment(&prog, &exif_app1(8, true))).unwrap();
    assert_eq!((rotated.width, rotated.height), (32, 48));
    let mean = |img: &mm_ai_train_engine::image::GrayImage| {
        img.pixels.iter().sum::<f32>() / img.pixels.len() as f32
    };
    assert!((mean(&plain) - mean(&rotated)).abs() < 1e-6);
}

#[test]
fn malformed_exif_is_ignored_not_an_error() {
    let base = b64(RESTART_16X16);
    // Orientation values outside 1..=8.
    for orientation in [0u16, 9, 0xFFFF] {
        let img = decode_jpeg(&splice_segment(&base, &exif_app1(orientation, true))).unwrap();
        assert_eq!((img.width, img.height), (16, 16));
        assert!((img.pixels[4 * 16 + 4] - 152.0 / 255.0).abs() < 0.01);
    }
    // APP1 Exif with garbage TIFF, and an XMP APP1 (ignored) before
    // a valid EXIF APP1 (still honoured).
    let mut garbage = vec![0xFF, 0xE1, 0, 16];
    garbage.extend_from_slice(b"Exif\0\0garbage!");
    let img = decode_jpeg(&splice_segment(&base, &garbage)).unwrap();
    assert!((img.pixels[4 * 16 + 4] - 152.0 / 255.0).abs() < 0.01);

    let xmp_body = b"http://ns.adobe.com/xap/1.0/\0<x/>";
    let mut xmp = vec![0xFF, 0xE1];
    xmp.extend_from_slice(&((xmp_body.len() + 2) as u16).to_be_bytes());
    xmp.extend_from_slice(xmp_body);
    let jpeg = splice_segment(&splice_segment(&base, &exif_app1(3, false)), &xmp);
    let img = decode_jpeg(&jpeg).unwrap();
    // Orientation 3: TL quadrant is the stored BR (116).
    assert!((img.pixels[4 * 16 + 4] - 116.0 / 255.0).abs() < 0.01);
}

#[test]
fn rejects_unsupported_variants_with_clear_errors() {
    // 12-bit SOF0 header.
    let mut twelve = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 12, 0, 16, 0, 16, 1, 1, 0x11, 0,
    ];
    let err = decode_jpeg(&twelve).unwrap_err().to_string();
    assert!(err.contains("12-bit"), "{err}");

    // Arithmetic coding: SOF9 and DAC markers.
    twelve[3] = 0xC9;
    twelve[6] = 8;
    let err = decode_jpeg(&twelve).unwrap_err().to_string();
    assert!(err.contains("arithmetic"), "{err}");
    let dac = [0xFF, 0xD8, 0xFF, 0xCC, 0, 4, 0, 0];
    let err = decode_jpeg(&dac).unwrap_err().to_string();
    assert!(err.contains("arithmetic"), "{err}");

    // 4-component (CMYK) SOF0.
    let cmyk = [
        0xFF, 0xD8, 0xFF, 0xC0, 0, 17, 8, 0, 16, 0, 16, 4, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1, 4,
        0x11, 1,
    ];
    let err = decode_jpeg(&cmyk).unwrap_err().to_string();
    assert!(err.contains("4-component"), "{err}");

    // Absurd dimensions hit the pixel cap before any allocation.
    let huge = [
        0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 8, 0xEA, 0x60, 0xEA, 0x60, 1, 1, 0x11, 0,
    ];
    let err = decode_jpeg(&huge).unwrap_err().to_string();
    assert!(err.contains("too large"), "{err}");
}

#[test]
fn rejects_non_jpeg_and_truncated_input() {
    assert!(!is_jpeg(b""));
    assert!(!is_jpeg(b"\x89PNG\r\n\x1a\n"));
    assert!(decode_jpeg(b"").is_err());
    assert!(decode_jpeg(b"not a jpeg at all").is_err());
    assert!(decode_jpeg(&[0xFF, 0xD8]).is_err());

    for fixture in [COLOR_420, GRAY_CIRCLE, RESTART_16X16] {
        let bytes = b64(fixture);
        // Every truncation: never panic; anything well short of the
        // complete scan must be an error (missing only EOI may pass).
        for n in 0..bytes.len() {
            let result = decode_jpeg(&bytes[..n]);
            if n + 8 < bytes.len() {
                assert!(result.is_err(), "prefix {n}/{} decoded", bytes.len());
            }
        }
        assert!(decode_jpeg(&bytes[..bytes.len() / 2]).is_err());
    }

    // Progressive truncations never panic. A prefix ending after a
    // complete DC scan may legitimately decode (DC-only progressive
    // is valid), so only the header region must error.
    let bytes = b64(COLOR_PROG);
    for n in 0..bytes.len() {
        let result = decode_jpeg(&bytes[..n]);
        if n <= 32 {
            assert!(result.is_err(), "progressive prefix {n} decoded");
        }
        if let Ok(img) = result {
            assert_eq!(img.pixels.len(), img.width * img.height);
        }
    }
}

#[test]
fn corrupt_input_never_panics() {
    // Deterministic single/multi-byte mutations across header + entropy,
    // for a sequential and a progressive fixture.
    for fixture in [COLOR_420, COLOR_PROG] {
        corrupt_fixture_never_panics(fixture);
    }
}

fn corrupt_fixture_never_panics(fixture: &str) {
    let bytes = b64(fixture);
    let mut state = 0x2545_F491u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..500 {
        let mut mutated = bytes.clone();
        for _ in 0..1 + (next() % 4) {
            let i = (next() as usize) % mutated.len();
            mutated[i] = next() as u8;
        }
        // Ok (still decodable) or Err are both fine; a panic fails here.
        if let Ok(img) = decode_jpeg(&mutated) {
            assert_eq!(img.pixels.len(), img.width * img.height);
            assert!(img.pixels.iter().all(|p| p.is_finite()));
        }
    }
    // Pure garbage after SOI, and zeroed entropy data.
    assert!(decode_jpeg(&[0xFF, 0xD8, 0xFF, 0xDA, 0, 0]).is_err());
    let mut zeroed = b64(GRAY_CIRCLE);
    for b in &mut zeroed[400..] {
        *b = 0;
    }
    let _ = decode_jpeg(&zeroed); // must not panic
}
