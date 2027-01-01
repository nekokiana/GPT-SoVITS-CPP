package io.github.nekokiana.gsv;

import java.nio.charset.StandardCharsets;

/** Run on a worker thread and close when done. Keep this class name in R8. */
public final class Gsv implements AutoCloseable {
    static { System.loadLibrary("gsv"); }
    private long handle;

    public Gsv(String models) {
        handle = open(models.getBytes(StandardCharsets.UTF_8));
    }

    public synchronized byte[] synthesize(String options, byte[]... wavs) {
        if (handle == 0) throw new IllegalStateException("Closed");
        return run(handle, options.getBytes(StandardCharsets.UTF_8), wavs);
    }

    @Override public synchronized void close() {
        if (handle != 0) destroy(handle);
        handle = 0;
    }

    private static native long open(byte[] directory);
    private static native byte[] run(long handle, byte[] options, byte[][] wavs);
    private static native void destroy(long handle);
}
