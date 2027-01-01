package io.github.nekokiana.gsv;

import java.nio.charset.StandardCharsets;

/** Run on a worker thread and close when done. Keep this class name in R8. */
public final class Gsv implements AutoCloseable {
    static { System.loadLibrary("gsv"); }
    private long handle;

    public Gsv(String models) {
        handle = open(models.getBytes(StandardCharsets.UTF_8));
    }

    private long engine() {
        if (handle == 0) throw new IllegalStateException("Closed");
        return handle;
    }

    public synchronized void registerModel(String id, String models) {
        register(engine(), id.getBytes(StandardCharsets.UTF_8), models.getBytes(StandardCharsets.UTF_8));
    }

    public synchronized void load(String options) {
        loadModel(engine(), options.getBytes(StandardCharsets.UTF_8));
    }

    public synchronized void unload() { unloadModel(engine()); }

    public synchronized void setReference(byte[]... wavs) { store(engine(), wavs); }

    public synchronized String status() {
        return new String(snapshot(engine()), StandardCharsets.UTF_8);
    }

    public synchronized byte[] synthesize(String options, byte[]... wavs) {
        return run(engine(), options.getBytes(StandardCharsets.UTF_8), wavs);
    }

    @Override public synchronized void close() {
        if (handle != 0) destroy(handle);
        handle = 0;
    }

    private static native void register(long handle, byte[] id, byte[] directory);
    private static native void loadModel(long handle, byte[] options);
    private static native void unloadModel(long handle);
    private static native void store(long handle, byte[][] wavs);
    private static native byte[] snapshot(long handle);
    private static native long open(byte[] directory);
    private static native byte[] run(long handle, byte[] options, byte[][] wavs);
    private static native void destroy(long handle);
}
